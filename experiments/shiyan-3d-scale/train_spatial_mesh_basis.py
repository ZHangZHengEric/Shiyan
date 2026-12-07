"""Fit a continuous image-conditioned mesh correction on a fixed photo audit."""

import argparse
import json
from pathlib import Path
from statistics import mean

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from trimesh import Trimesh
from trimesh.sample import sample_surface

from audit_exported_geometry import contains_in_batches
from evaluate import reference_uniform_points
from grid_boundary_supervision import GridBoundaryTargets
from mesh_lattice_targets import DenseLatticeTargets
from mesh_orthographic_rays import OrthographicTargets
from native_codec import decode_geometry
from shape_codec import (
    codec_from_checkpoint,
    encode_view_prefixes,
    fixed_training_view_indices,
    fixed_training_view_pool,
    image_encoder_from_checkpoint,
    mesh_grid_boundary_loss,
    mesh_interval_boundary_loss,
    refine_training_lattice,
    sample_mesh_lattice,
    sample_volume_logits,
    stratified_probe_lovasz_loss,
)
from shiyan.three_d.assets import Asset
from shiyan.three_d.checkpoint import save_checkpoint
from shiyan.three_d.data import file_digest, image_tensor, write_json
from shiyan.three_d.mesh_head import SpatialMeshBasis, mesh_head_from_checkpoint
from shiyan.three_d.train import balanced_side_mean
from uniform_geometry_probes import UniformGeometryProbes


class AnchoredCondition(nn.Module):
    """Learn a continuous linear map with zero response on frozen features."""

    def __init__(self, protected, targets, output_channels, feature_width=0):
        super().__init__()
        protected, targets = [
            values.detach().cpu().double() for values in (protected, targets)
        ]
        self.features = None
        if feature_width:
            self.features = nn.Linear(protected.shape[1], feature_width).requires_grad_(
                False
            )
        protected, targets = [self.expand(values) for values in (protected, targets)]
        _, values, vectors = torch.linalg.svd(protected, full_matrices=True)
        rank = int((values > values.max() * 1e-10).sum())
        nullspace = vectors[rank:].T
        projected = targets @ nullspace
        _, target_values, right = torch.linalg.svd(projected, full_matrices=False)
        if not target_values.numel() or target_values.max() < 1e-7:
            raise ValueError("the protected features leave no usable target directions")
        supported = target_values > target_values.max() * 0.01
        directions = nullspace @ right[supported].T
        floor = 2e-5 if feature_width else 0.001
        directions = directions / target_values[supported].clamp_min(floor)
        self.register_buffer("directions", directions.float())
        self.linear = nn.Linear(directions.shape[1], output_channels, bias=False)

    def expand(self, descriptor):
        if self.features is None:
            return F.pad(descriptor, (0, 1), value=1.0)
        return F.gelu(
            F.linear(
                descriptor,
                self.features.weight.to(descriptor),
                self.features.bias.to(descriptor),
            )
        )

    def forward(self, descriptor):
        return self.linear(self.expand(descriptor) @ self.directions)

    def as_gelu_weights(self):
        folded = self.linear.weight @ self.directions.T
        if self.features is not None:
            return {
                "condition.0.weight": self.features.weight,
                "condition.0.bias": self.features.bias,
                "condition.2.weight": folded,
                "condition.2.bias": folded.new_zeros(len(folded)),
            }
        weight, bias = folded[:, :-1], folded[:, -1]
        eye = torch.eye(len(weight), device=weight.device, dtype=weight.dtype)
        # GELU(x) - GELU(-x) is exactly x.
        return {
            "condition.0.weight": torch.cat((weight, -weight)),
            "condition.0.bias": torch.cat((bias, -bias)),
            "condition.2.weight": torch.cat((eye, -eye), dim=1),
            "condition.2.bias": torch.zeros_like(bias),
        }


class SurfaceBasisContinuation(nn.Module):
    def __init__(self, base, correction_rank=None, subdivide_axis=None):
        super().__init__()
        self.base = base
        shape = list(base.basis.shape[1:])
        if subdivide_axis is not None:
            shape[subdivide_axis] = 2 * shape[subdivide_axis] - 1
        self.correction = SpatialMeshBasis(correction_rank or len(base.basis), shape)

    def forward(self, volume, shape):
        return self.base(volume, shape) + self.correction(volume, shape)

    def grouped(self, volume, shape, sizes):
        return [
            *self.base.grouped(volume, shape, sizes[:-1]),
            self.correction(volume, shape),
        ]

    def merged_weights(self, mesh_head):
        weights = {
            key: value
            for key, value in mesh_head.state_dict().items()
            if not key.startswith("surface_offset_basis.")
        }
        base = self.base.state_dict()
        if isinstance(self.correction.condition, AnchoredCondition):
            correction = {"basis": self.correction.basis.detach()}
            correction.update(self.correction.condition.as_gelu_weights())
        else:
            correction = self.correction.state_dict()
        for key in base:
            parts = (base[key], correction[key])
            if key == "basis" and parts[0].shape[1:] != parts[1].shape[1:]:
                subdivided = F.interpolate(
                    parts[0][None],
                    size=parts[1].shape[1:],
                    mode="trilinear",
                    align_corners=True,
                )[0]
                parts = (subdivided, parts[1])
            weights[f"surface_offset_basis.{key}"] = (
                torch.block_diag(*parts)
                if key == "condition.2.weight"
                else torch.cat(parts)
            )
        return weights


@torch.no_grad()
def sampled_surface_alignment(lattice, head, reference, seed, device, band=0.006):
    vertices, faces = head.triangulate_lattice(*lattice[:2], bounds=lattice[2])[0]
    predicted = Trimesh(vertices.cpu().numpy(), faces.cpu().numpy(), process=False)
    points, indices = sample_surface(predicted, 6144, seed=seed)
    nearest = [
        reference.nearest.on_surface(chunk) for chunk in np.array_split(points, 48)
    ]
    distances = np.concatenate([item[1] for item in nearest])
    faces = np.concatenate([item[2] for item in nearest])
    normal_agreement = (
        predicted.face_normals[indices] * reference.face_normals[faces]
    ).sum(-1)
    valid = (distances <= band) & (normal_agreement > 0.35)
    if valid.sum() < 256:
        raise ValueError("too few corresponding predicted and reference surface points")
    points, distances = points[valid], distances[valid]
    inside = contains_in_batches(reference, points)
    distances = np.where(inside, -distances, distances)
    true_points, _ = sample_surface(reference, 4096, seed=seed + 1)
    target_xyz = torch.as_tensor(
        np.concatenate([points, true_points]), dtype=torch.float32, device=device
    )[None]
    true_logits, true_slopes = sample_mesh_lattice(
        lattice, target_xyz[:, len(points) :], return_slope=True
    )
    keep_true = (true_logits.abs() / true_slopes.clamp_min(25))[0].cpu().numpy() <= band
    if keep_true.sum() < 256:
        raise ValueError("too few reference surface points near the predicted surface")
    targets = torch.as_tensor(
        np.concatenate([distances, np.zeros(len(true_points))]),
        dtype=torch.float32,
        device=device,
    )[None]
    keep = np.concatenate([np.ones(len(points), dtype=bool), keep_true])
    return (
        target_xyz[:, keep],
        targets[:, keep],
        {
            "predicted_samples": len(points),
            "reference_samples": int(keep_true.sum()),
            "mean_surface_gap": float(np.abs(distances).mean()),
            "outward_mean": float(distances.mean()),
        },
    )


@torch.no_grad()
def protected_surface_samples(lattice, head, seed):
    bounds = lattice[2]
    vertices, faces = head.triangulate_lattice(*lattice[:2], bounds=bounds)[0]
    mesh = Trimesh(vertices.cpu().numpy(), faces.cpu().numpy(), process=False)
    points, _ = sample_surface(mesh, 4096, seed=seed)
    xyz = bounds.new_tensor(points)[None]
    lo, hi = bounds.unbind(1)
    return 2 * (xyz - lo[:, None]) / (hi - lo)[:, None] - 1


def validate_audit(path, checkpoint, names, photo_indices, resolution):
    audit = json.loads(path.read_text())
    rows = {row["asset"]: row for row in audit["rows"]}
    counts = list(range(1, 9))
    if (
        audit["split"] != "train"
        or audit["view_source"] != "fixed-training"
        or Path(audit["geometry_checkpoint"]).resolve() != checkpoint.resolve()
        or not audit["checkpoint_trained_with_fixed_examples"]
        or audit["resolution"] != resolution
        or audit["view_counts"] != counts
        or not 0 < audit.get("paired_probe_count", 0) < audit["dense_probe_count"]
        or set(rows) != set(names)
        or len(rows) != len(audit["rows"])
    ):
        raise ValueError(
            "use the complete paired mesh audit from the source checkpoint"
        )

    scores = []
    for name, indices in zip(names, photo_indices, strict=True):
        row = rows[name]
        if (
            row["prepared_view_indices"] != indices
            or [result["views"] for result in row["results"]] != counts
        ):
            raise ValueError(f"fixed photos do not match the mesh audit for {name}")
        scores.append(
            [
                min(result["dense_mesh_iou"], result["paired_mesh_iou"])
                if result["watertight"]
                else 0.0
                for result in row["results"]
            ]
        )
    return scores, audit["mesh_coarse_displacement"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "dataset",
        "checkpoint",
        "audit",
        "uniform",
        "interior",
        "boundary",
        "output",
    ):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=420)
    parser.add_argument("--validation-interval", type=int, default=70)
    parser.add_argument("--selection-points", type=int, default=131072)
    parser.add_argument("--grid-learning-rate", type=float, default=0.003)
    parser.add_argument("--boundary-sign-margin", action="store_true")
    parser.add_argument("--preservation-weight", type=float, default=0.3)
    parser.add_argument("--guard-near-threshold", action="store_true")
    parser.add_argument("--validate-all-failing-views", action="store_true")
    parser.add_argument("--protect-predicted-surface", action="store_true")
    parser.add_argument("--anchor-condition", action="store_true")
    parser.add_argument("--anchor-feature-width", type=int, default=0)
    parser.add_argument("--independent-offset-limit", type=float)
    parser.add_argument("--alignment-band", type=float, default=0.006)
    parser.add_argument("--subdivide-offset-axis", type=int, choices=range(3))
    parser.add_argument("--offset-grid-rank", type=int)
    parser.add_argument("--interval-boundary-targets", type=Path)
    parser.add_argument("--interval-boundary-weight", type=float, default=0.5)
    parser.add_argument("--interval-axis", type=int, choices=range(3))
    parser.add_argument("--world-logit-z-extent", type=float, default=0.36)
    update_mode = parser.add_mutually_exclusive_group()
    update_mode.add_argument("--adapt-condition", action="store_true")
    update_mode.add_argument("--learn-surface-offset", action="store_true")
    update_mode.add_argument("--align-surface", action="store_true")
    update_mode.add_argument("--fit-dense-lattice", action="store_true")
    parser.add_argument("--failure-min-iou", type=float, default=0.0)
    parser.add_argument("--failure-max-iou", type=float, default=1.0)
    parser.add_argument("--training-views", type=int, nargs="+", choices=range(1, 9))
    parser.add_argument("--empty-space-weight", type=float, default=1.0)
    args = parser.parse_args()
    if (
        args.output.exists()
        or min(args.steps, args.validation_interval, args.selection_points) < 1
        or not 0 < args.grid_learning_rate < np.inf
        or not 0 < args.preservation_weight < np.inf
        or not 0 <= args.failure_min_iou < 0.9
        or not args.failure_min_iou < args.failure_max_iou <= 1
        or not 0 < args.empty_space_weight < np.inf
        or args.anchor_feature_width < 0
        or not 0 < args.alignment_band < np.inf
        or not 0 < args.interval_boundary_weight < np.inf
        or not 0 < args.world_logit_z_extent <= 1
    ):
        parser.error("use a new output path and positive training settings")

    device = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(0.37)
    torch.manual_seed(14932)
    source = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    manifest_path = args.dataset / "manifest.json"
    if source.get("fixed_training_examples") != file_digest(manifest_path):
        parser.error("checkpoint is not bound to these fixed training photographs")
    has_basis = "spatial_basis.basis" in source["mesh_head"]
    continuing = (
        args.adapt_condition
        or args.learn_surface_offset
        or args.align_surface
        or args.fit_dense_lattice
    )
    if not source.get("mesh_compact_bounds") or continuing != has_basis:
        parser.error(
            "use a continuation mode for a compact mesh checkpoint with a spatial basis"
        )
    if args.learn_surface_offset and (
        not args.boundary_sign_margin
        or "surface_offset_basis.basis" in source["mesh_head"]
    ):
        parser.error("start a new surface offset basis with --boundary-sign-margin")
    if args.align_surface and (
        not args.boundary_sign_margin
        or "surface_offset_basis.basis" not in source["mesh_head"]
    ):
        parser.error(
            "align an existing surface offset basis with --boundary-sign-margin"
        )
    if args.protect_predicted_surface and not (
        args.align_surface and args.guard_near_threshold
    ):
        parser.error(
            "protect sampled surfaces with --align-surface and --guard-near-threshold"
        )
    if args.anchor_condition and not (args.align_surface or args.fit_dense_lattice):
        parser.error("anchor the condition for a surface or dense lattice continuation")
    if args.fit_dense_lattice and "world_logit_basis.basis" in source["mesh_head"]:
        parser.error("dense lattice fitting starts with a new world logit grid")
    if args.anchor_feature_width and not args.anchor_condition:
        parser.error("use expanded features with --anchor-condition")
    if args.independent_offset_limit is not None and (
        not args.align_surface or not 0 < args.independent_offset_limit < np.inf
    ):
        parser.error("use a positive independent amplitude with --align-surface")
    if args.subdivide_offset_axis is not None and args.independent_offset_limit is None:
        parser.error("subdivide the grid only for an independent surface offset group")
    if args.offset_grid_rank is not None and (
        not args.align_surface or args.offset_grid_rank < 1
    ):
        parser.error("use a positive continuation rank with --align-surface")
    resolution = source["mesh_training_resolution"]
    manifest = json.loads(manifest_path.read_text())
    train = [(row, None) for row in manifest["assets"] if row["split"] == "train"]
    preparation = json.loads((args.dataset / "preparation.json").read_text())
    paths_by_digest = {
        entry["digest"]: Path(entry["path"]) for entry in preparation["sources"]
    }
    source_paths = [paths_by_digest[row["digest"]] for row, _ in train]
    names = [path.stem for path in source_paths]
    pool = fixed_training_view_pool(manifest)
    photo_indices = [
        fixed_training_view_indices(i, pool).tolist() for i in range(len(train))
    ]
    scores, coarse_displacement = validate_audit(
        args.audit, args.checkpoint, names, photo_indices, resolution
    )
    failures = [
        (i, views)
        for i, row in enumerate(scores)
        if args.failure_min_iou <= min(row[1:]) < args.failure_max_iou
        for views, score in enumerate(row, 1)
        if (args.training_views is None or views in args.training_views)
        and score < (0.70 if views == 1 else 0.90)
    ]
    keep = [
        (i, views)
        for i, row in enumerate(scores)
        for views, score in enumerate(row, 1)
        if score >= (0.70 if views == 1 else 0.90)
    ]
    if not failures or not keep:
        parser.error("need both failing and passing training prefixes")
    selection = failures
    if not (args.adapt_condition or args.validate_all_failing_views):
        selection = [
            min(cases, key=lambda case: scores[case[0]][case[1] - 1])
            for i in sorted({case[0] for case in failures})
            if (cases := [case for case in failures if case[0] == i])
        ]
    guard = []
    if args.guard_near_threshold:
        ranked = sorted(
            (case for case in keep if case[1] > 1),
            key=lambda case: scores[case[0]][case[1] - 1],
        )
        for case in ranked:
            if case[0] not in {previous[0] for previous in guard}:
                guard.append(case)
            if len(guard) == (12 if args.protect_predicted_surface else 6):
                break
    probes = UniformGeometryProbes(
        args.uniform,
        manifest_path,
        train,
        16384,
        device,
        stratify=True,
        interior_path=args.interior,
    )
    boundary = GridBoundaryTargets(
        args.boundary,
        manifest_path,
        [row["digest"] for row, _ in train],
        resolution,
        device,
        samples=8192,
    )
    interval_targets = (
        OrthographicTargets(
            args.interval_boundary_targets,
            manifest_path,
            [row["digest"] for row, _ in train],
            device,
            include_interiors=True,
        )
        if args.interval_boundary_targets
        else None
    )
    encoder = (
        image_encoder_from_checkpoint(source).to(device).eval().requires_grad_(False)
    )
    encoder.load_state_dict(source["encoder"])
    codec = codec_from_checkpoint(source).to(device).eval().requires_grad_(False)
    codec.load_state_dict(source["codec"])
    mesh_head = (
        mesh_head_from_checkpoint(
            source,
            coarse_displacement=coarse_displacement,
            spatial_basis=None if continuing else (8, 96),
            surface_offset_basis=(8, 96) if args.learn_surface_offset else None,
            world_logit_basis=(1, 256) if args.fit_dense_lattice else None,
        )
        .to(device)
        .eval()
        .requires_grad_(False)
    )
    basis = (
        mesh_head.surface_offset_basis
        if args.learn_surface_offset
        else mesh_head.spatial_basis
    )
    continuation = None
    if args.fit_dense_lattice:
        mesh_head.world_logit_z_extent = args.world_logit_z_extent
        basis = mesh_head.world_logit_basis
    if args.align_surface:
        continuation = SurfaceBasisContinuation(
            mesh_head.surface_offset_basis,
            args.offset_grid_rank,
            args.subdivide_offset_axis,
        ).to(device)
        mesh_head.surface_offset_basis = continuation
        basis = continuation.correction
        if args.independent_offset_limit is not None:
            existing = mesh_head.surface_offset_groups or (
                (len(continuation.base.basis), 0.004),
            )
            mesh_head.surface_offset_groups = (
                *existing,
                (len(basis.basis), args.independent_offset_limit),
            )
        elif mesh_head.surface_offset_groups:
            parser.error("a grouped offset continuation needs its own amplitude")
    basis.condition.requires_grad_(True)
    basis.basis.requires_grad_(not args.adapt_condition)
    center, scale = [part.to(device) for part in source["normalization"]]
    codes = {}
    descriptors = {}
    with torch.no_grad():
        for i, (row, _) in enumerate(train):
            with np.load(args.dataset / row["file"], allow_pickle=False) as cache:
                photos = torch.stack(
                    [image_tensor(image) for image in cache["images"][photo_indices[i]]]
                )[None].to(device)
            prefixes = encode_view_prefixes(
                encoder, photos, range(1, 9), source["object_frame"]
            )
            for views, code in prefixes.items():
                denormalized = code * scale + center
                codes[i, views] = denormalized
                if args.anchor_condition or (i, views) not in failures:
                    volume, _ = decode_geometry(codec, denormalized)
                    descriptors[i, views] = basis.descriptor(volume)
    protected = (
        [case for case in descriptors if case not in failures] if continuing else keep
    )
    retained = torch.cat([descriptors[case] for case in protected])
    if args.anchor_condition:
        targets = torch.cat([descriptors[case] for case in failures])
        basis.condition = AnchoredCondition(
            retained, targets, basis.basis.shape[0], args.anchor_feature_width
        ).to(device)
        print(
            json.dumps(
                {
                    "anchor_features": len(retained),
                    "usable_directions": basis.condition.directions.shape[1],
                    "max_anchor_abs": basis.coefficients(retained).abs().max().item(),
                    "mean_target_abs": basis.coefficients(targets).abs().mean().item(),
                }
            ),
            flush=True,
        )
    retained_target = (
        basis.coefficients(retained).detach() if args.adapt_condition else 0.0
    )
    retained_weights = retained.new_ones(len(protected))
    if guard:
        margins = retained.new_tensor(
            [
                scores[i][views - 1] - (0.70 if views == 1 else 0.90)
                for i, views in protected
            ]
        )
        retained_weights += 4 * (-margins.abs() / 0.012).exp()
    validation_seed = 9345283
    validation = {}
    for i in sorted({case[0] for case in selection + guard}):
        points = reference_uniform_points(
            np.random.default_rng([validation_seed, i]), args.selection_points
        )
        labels = contains_in_batches(Asset(source_paths[i]).solid, points)
        validation[i] = (
            torch.from_numpy(points)[None].to(device),
            torch.from_numpy(labels)[None].to(device),
        )

    def lattice_for(case):
        with torch.no_grad():
            volume, detail = decode_geometry(codec, codes[case])
        return refine_training_lattice(
            mesh_head, volume, resolution, compact=True, detail=detail
        )

    @torch.no_grad()
    def selection_iou(cases):
        scores = {}
        for case in cases:
            lattice = lattice_for(case)
            i, views = case
            points, occupied = validation[i]
            predicted = torch.cat(
                [
                    sample_mesh_lattice(lattice, chunk) > 0
                    for chunk in points.split(32768, dim=1)
                ],
                dim=1,
            )
            scores[f"{names[i]}:{views}"] = (
                (predicted & occupied).sum() / (predicted | occupied).sum().clamp_min(1)
            ).item()
        return scores

    added = 0 if args.adapt_condition else sum(p.numel() for p in basis.parameters())
    if continuation is not None:
        prefix = "surface_offset_basis."
        merged = continuation.merged_weights(mesh_head)
        added = sum(v.numel() for k, v in merged.items() if k.startswith(prefix))
        added -= sum(
            v.numel() for k, v in source["mesh_head"].items() if k.startswith(prefix)
        )
        del merged
    elif args.fit_dense_lattice and isinstance(basis.condition, AnchoredCondition):
        added = basis.basis.numel() + sum(
            value.numel() for value in basis.condition.as_gelu_weights().values()
        )
    args.output.mkdir(parents=True)
    groups = [{"params": basis.condition.parameters(), "lr": 0.001}]
    if basis.basis.requires_grad:
        groups.append({"params": [basis.basis], "lr": args.grid_learning_rate})
    optimizer = torch.optim.AdamW(groups, weight_decay=0)
    generator = np.random.default_rng(32922)
    best = None
    trace = []
    order = []
    baseline_guard = selection_iou(guard)
    measured_surfaces = {}
    dense_surfaces = {}
    protected_surfaces = []
    if args.align_surface:
        references = {i: Asset(source_paths[i]).solid for i in {i for i, _ in failures}}
        for case in failures:
            i, views = case
            with torch.no_grad():
                lattice = lattice_for(case)
                measured_surfaces[case] = sampled_surface_alignment(
                    lattice,
                    mesh_head,
                    references[i],
                    417203 + 101 * i + views,
                    device,
                    args.alignment_band,
                )
            print(
                json.dumps({f"{names[i]}:{views}": measured_surfaces[case][2]}),
                flush=True,
            )
    if args.protect_predicted_surface:
        for case in guard:
            with torch.no_grad():
                points = protected_surface_samples(
                    lattice_for(case), mesh_head, 45219 + case[0]
                )
            protected_surfaces.append((descriptors[case], points))
    if args.fit_dense_lattice:
        references = {i: Asset(source_paths[i]).solid for i in {i for i, _ in failures}}
        for case in failures:
            with torch.no_grad():
                lattice = lattice_for(case)
                targets = DenseLatticeTargets(
                    references[case[0]], lattice[2], lattice[0]
                )
                dense_surfaces[case] = targets
                print(
                    json.dumps(
                        {
                            "asset": names[case[0]],
                            "views": case[1],
                            "odd_columns": targets.odd_columns,
                            "interior_vertices": targets.groups[0].numel(),
                            "near_exterior_vertices": targets.groups[1].numel(),
                        }
                    ),
                    flush=True,
                )
    sampled_vertices = torch.Generator(device=device).manual_seed(840217)
    for step in range(args.steps + 1):
        if step % args.validation_interval == 0 or step == args.steps:
            verification = selection_iou(selection)
            score = mean(verification.values())
            preservation = selection_iou(guard)
            decline = max(
                (baseline_guard[key] - value for key, value in preservation.items()),
                default=0.0,
            )
            target = score
            if args.adapt_condition or args.validate_all_failing_views:
                by_asset = {}
                for key, value in verification.items():
                    asset = key.rsplit(":", 1)[0]
                    by_asset[asset] = min(by_asset.get(asset, 1.0), value)
                target = (score + mean(by_asset.values())) / 2
            objective = target - 2 * max(0.0, decline - 0.002)
            record = {
                "step": step,
                "selection_iou": score,
                "cases": verification,
                "guard": preservation,
                "selection_objective": objective,
            }
            trace.append(record)
            print(json.dumps(record), flush=True)
            if best is None or objective > best["selection_objective"]:
                best = record
                weights = (
                    continuation.merged_weights(mesh_head)
                    if continuation is not None
                    else mesh_head.state_dict()
                )
                if args.fit_dense_lattice and isinstance(
                    basis.condition, AnchoredCondition
                ):
                    prefix = "world_logit_basis."
                    weights = {
                        key: value
                        for key, value in weights.items()
                        if not key.startswith(prefix + "condition.")
                    }
                    weights.update(
                        {
                            prefix + key: value
                            for key, value in basis.condition.as_gelu_weights().items()
                        }
                    )
                save_checkpoint(
                    args.output / "model.pt",
                    {
                        **source,
                        "mesh_head": weights,
                        "mesh_coarse_displacement": coarse_displacement,
                        "mesh_surface_offset_groups": mesh_head.surface_offset_groups,
                        "mesh_world_logit_z_extent": mesh_head.world_logit_z_extent,
                        "mesh_world_logit_surface_band": mesh_head.world_logit_surface_band,
                        "geometry_parameters": source["geometry_parameters"] + added,
                    },
                )
            write_json(
                args.output / "training.json",
                {
                    "added_parameters": added,
                    "failures": len(failures),
                    "retained": len(protected),
                    "selection_seed": validation_seed,
                    "selection_points": args.selection_points,
                    "boundary_sign_margin": args.boundary_sign_margin,
                    "learn_surface_offset": args.learn_surface_offset,
                    "protected_surface_cases": len(protected_surfaces),
                    "anchor_condition": args.anchor_condition,
                    "surface_alignment": {
                        f"{names[i]}:{views}": data[2]
                        for (i, views), data in measured_surfaces.items()
                    },
                    "surface_offset_groups": mesh_head.surface_offset_groups,
                    "alignment_band": args.alignment_band,
                    "dense_lattice_cases": len(dense_surfaces),
                    "preservation_weight": args.preservation_weight,
                    "empty_space_weight": args.empty_space_weight,
                    "best": best,
                    "trace": trace,
                },
            )
        if step == args.steps:
            break
        if not order:
            order = generator.permutation(len(failures)).tolist()
        case = failures[order.pop()]
        index = torch.tensor([case[0]], device=device)
        lattice = lattice_for(case)
        points, fraction = probes.draw_stratified(index, 8192)
        logits = sample_mesh_lattice(lattice, points)
        corners, distance = boundary.world_points(index)
        retained_error = (
            (basis.coefficients(retained) - retained_target).square().mean(dim=1)
        )
        stable = (retained_error * retained_weights).sum() / retained_weights.sum()
        overlap = stratified_probe_lovasz_loss(logits, 8192, fraction)
        if args.boundary_sign_margin:
            corner_logits, slope = sample_mesh_lattice(
                lattice, corners, return_slope=True
            )
            signed_margin = (
                corner_logits / slope.detach().clamp_min(25)
            ) * -distance.sign()
            violation = (distance.abs().clamp(max=0.003) - signed_margin).relu()
            violation = torch.where(
                distance > 0, violation * args.empty_space_weight, violation
            )
            boundary_loss = balanced_side_mean(
                violation, distance < 0, distance > 0
            ).mean()
            geometry_loss = 0.10 * overlap + 150 * boundary_loss
            if args.learn_surface_offset:
                predicted = -corner_logits / slope.detach().clamp_min(25)
                errors = F.smooth_l1_loss(
                    predicted.clamp(-0.012, 0.012),
                    distance.clamp(-0.012, 0.012),
                    beta=0.001,
                    reduction="none",
                )
                skin = distance.abs() <= 0.008
                displacement_error = balanced_side_mean(
                    errors, skin & (distance < 0), skin & (distance > 0)
                ).mean()
                geometry_loss = geometry_loss + 225 * displacement_error
            if args.align_surface:
                measured_points, target_distance, _ = measured_surfaces[case]
                values, slopes = sample_mesh_lattice(
                    lattice, measured_points, return_slope=True
                )
                predicted_distance = -values / slopes.detach().clamp_min(25)
                alignment_loss = F.smooth_l1_loss(
                    predicted_distance, target_distance, beta=0.00075
                )
                geometry_loss = 0.45 * geometry_loss + 650 * alignment_loss
        else:
            boundary_loss = mesh_grid_boundary_loss(
                lattice, corners, distance, sdf_logit_scale=100, wrong_sign_weight=1.0
            )
            geometry_loss = overlap + boundary_loss
        loss = geometry_loss + args.preservation_weight * stable
        if dense_surfaces:
            sites, signed = dense_surfaces[case].draw(sampled_vertices)
            field_logits = lattice[0].flatten()[sites]
            dense_loss = F.smooth_l1_loss(
                field_logits / 4, (signed / 0.0018).clamp(-4, 4)
            )
            loss = 0.45 * loss + dense_loss
        if interval_targets is not None:
            intervals = interval_targets.draw_boundaries(
                index, count=1024, axis=args.interval_axis
            )
            loss = loss + args.interval_boundary_weight * mesh_interval_boundary_loss(
                lattice, intervals
            )
        if protected_surfaces:
            descriptor, points = protected_surfaces[step % len(protected_surfaces)]
            offset_grid = (
                basis.coefficients(descriptor) @ basis.basis.flatten(1)
            ).reshape(1, 1, *basis.basis.shape[1:])
            offset_at_surface = sample_volume_logits(offset_grid, points)
            loss = loss + 1.5 * F.smooth_l1_loss(
                offset_at_surface, torch.zeros_like(offset_at_surface), beta=0.025
            )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step == 0 or (step + 1) % 35 == 0:
            print(
                json.dumps(
                    {"step": step + 1, "loss": loss.item(), "keep": stable.item()}
                ),
                flush=True,
            )


if __name__ == "__main__":
    main()
