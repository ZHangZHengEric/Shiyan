"""Diagnose mesh decoder capacity by fitting photo latents to reference geometry."""

import argparse
import json
from math import isfinite
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from audit_exported_geometry import contains_in_batches, input_and_truth, measure_obj
from diagnose_geometry_codec import image_projection
from evaluate import reference_uniform_points
from grid_boundary_supervision import GridBoundaryTargets
from native_codec import decode_geometry
from shape_codec import (
    codec_from_checkpoint,
    encode_view_prefixes,
    fixed_training_view_indices,
    fixed_training_view_pool,
    image_encoder_from_checkpoint,
    latent_grid_size,
    load_optimized_latents,
    mesh_grid_boundary_loss,
    refine_training_lattice,
    sample_mesh_lattice,
    shape_basis_cohort_weights,
    stratified_probe_loss,
)
from shiyan.three_d.assets import Asset
from shiyan.three_d.data import file_digest, image_tensor, write_json
from shiyan.three_d.mesh_head import mesh_head_from_checkpoint
from uniform_geometry_probes import UniformGeometryProbes


def fit_latent(
    initial,
    lattice,
    targets,
    probes,
    index,
    selection,
    steps,
    learning_rate,
    basis=None,
):
    corners, distance = targets.world_points(index)
    selection_xyz, selection_labels = selection

    @torch.no_grad()
    def selection_score(latent):
        occupied = sample_mesh_lattice(lattice(latent), selection_xyz) > 0
        intersection = (occupied & selection_labels).sum()
        return (intersection / (occupied | selection_labels).sum().clamp_min(1)).item()

    parameters = (
        initial.clone() if basis is None else initial.new_zeros(1, basis.shape[1])
    ).requires_grad_(True)
    optimizer = torch.optim.Adam([parameters], lr=learning_rate)
    initial_score = best_score = selection_score(initial)
    best = initial
    trace = [{"step": 0, "selection_iou": initial_score}]
    for step in range(1, steps + 1):
        latent = (
            parameters
            if basis is None
            else initial + (parameters @ basis.T).reshape_as(initial)
        )
        field = lattice(latent)
        points, fraction = probes.draw_stratified(index, 2048)
        logits = sample_mesh_lattice(field, points)
        loss = (
            stratified_probe_loss(logits, 2048, fraction)
            + 0.7
            * mesh_grid_boundary_loss(field, corners, distance, sdf_logit_scale=100)
            + 0.02 * (latent - initial).square().mean()
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step % 10 == 0 or step == steps:
            if basis is not None:
                with torch.no_grad():
                    latent = initial + (parameters @ basis.T).reshape_as(initial)
            score = selection_score(latent)
            trace.append(
                {
                    "step": step,
                    "selection_iou": score,
                    "loss": loss.item(),
                    "latent_rms_change": (latent.detach() - initial)
                    .square()
                    .mean()
                    .sqrt()
                    .item(),
                }
            )
            if score > best_score:
                best_score, best = score, latent.detach().clone()
    return best, initial_score, best_score, trace


def teacher_projection_spaces(encoder, normalized, weights, rank):
    """Keep the current image directions and compare two equal-rank extensions."""
    shape_basis = encoder.shape_basis
    retained = len(shape_basis.basis)
    if not 0 < retained < rank:
        raise ValueError("the diagnostic must extend a nonempty trained shape basis")
    reference = shape_basis.basis.detach().cpu()
    extension = type(shape_basis)(rank, reference.shape[1])
    extension.basis[:retained].copy_(reference)
    spaces = {}
    with torch.no_grad():
        retained_weights = encoder.project[-1].weight.detach().cpu()
        retained_space = torch.linalg.qr(
            torch.cat((retained_weights, reference.T), dim=1), mode="reduced"
        ).Q
        for name, shape_weights in (("uniform", None), ("balanced", weights)):
            extension.initialize(
                encoder.project[-1], normalized, retained, shape_weights=shape_weights
            )
            directions = torch.cat(
                (retained_space, extension.basis[retained:].T), dim=1
            )
            spaces[name] = directions.to(normalized.device)
    return spaces


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("dataset", "checkpoint", "output"):
        parser.add_argument(f"--{argument}", type=Path, required=True)
    parser.add_argument("--uniform-probes", type=Path)
    parser.add_argument("--boundary-targets", type=Path)
    parser.add_argument("--asset", action="append", default=[])
    parser.add_argument("--latent-targets", type=Path)
    scoring = parser.add_mutually_exclusive_group()
    scoring.add_argument("--score-latent-targets", type=Path)
    scoring.add_argument("--score-latent-parts", type=Path)
    parser.add_argument("--project-teacher-rank", type=int)
    parser.add_argument("--project-teacher-additions", type=Path)
    parser.add_argument("--view-count", type=int, choices=range(1, 9), default=8)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument("--fit-resolution", type=int, default=256)
    parser.add_argument("--use-checkpoint-displacement", action="store_true")
    parser.add_argument("--restrict-to-image-subspace", action="store_true")
    parser.add_argument("--learning-rate", type=float, default=0.004)
    parser.add_argument("--selection-probes", type=int, default=65536)
    parser.add_argument("--scoring-probes", type=int, default=65536)
    args = parser.parse_args()
    if min(args.steps, args.selection_probes) < 1 or args.output.exists():
        parser.error("use positive step and selection counts, and a new output path")
    if not isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("use a finite positive learning rate")
    if args.scoring_probes < 65536:
        parser.error("scoring requires at least 65,536 independent points")
    if args.fit_resolution < 2:
        parser.error("the fitting lattice needs at least two sites per axis")
    if bool(args.asset) == bool(args.latent_targets):
        parser.error("specify diagnostic assets or a complete training latent archive")
    if args.latent_targets and args.latent_targets.exists():
        parser.error("use a new latent target archive")
    if args.score_latent_targets is not None or args.score_latent_parts is not None:
        if not args.asset or args.restrict_to_image_subspace:
            parser.error("score stored latents on named assets without refitting")
    elif args.uniform_probes is None or args.boundary_targets is None:
        parser.error("fitting requires uniform probes and boundary targets")
    if bool(args.project_teacher_rank) != bool(args.project_teacher_additions) or (
        args.project_teacher_rank and not args.score_latent_targets
    ):
        parser.error(
            "teacher projections require a scored archive, rank and additions metadata"
        )
    manifest_path = args.dataset / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    sources = {
        row["digest"]: Path(row["path"])
        for row in json.loads((args.dataset / "preparation.json").read_text())[
            "sources"
        ]
    }
    train = [
        (i, row) for i, row in enumerate(manifest["assets"]) if row["split"] == "train"
    ]
    selected = [
        (position, i, row, sources[row["digest"]])
        for position, (i, row) in enumerate(train)
        if not args.asset or sources[row["digest"]].stem in args.asset
    ]
    if args.asset and len(selected) != len(args.asset):
        parser.error("assets must identify distinct objects in the training split")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested but is unavailable")
    device = torch.device(args.device)
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if state.get("fixed_training_examples") != file_digest(manifest_path):
        parser.error("checkpoint and fixed training photos must share a manifest")
    with torch.no_grad():
        basis = (
            image_projection(state, device)[0]
            if args.restrict_to_image_subspace
            else None
        )
    head = mesh_head_from_checkpoint(
        state, coarse_displacement=None if args.use_checkpoint_displacement else True
    )
    if head is None:
        parser.error("checkpoint must include a learned mesh head")
    codec = codec_from_checkpoint(state)
    codec.load_state_dict(state["codec"])
    encoder = image_encoder_from_checkpoint(state)
    encoder.load_state_dict(state["encoder"])
    for model in (codec, encoder, head):
        model.to(device).eval().requires_grad_(False)
    center, scale = state.get("normalization") or (torch.zeros(1), torch.ones(1))
    center, scale = center.to(device), scale.to(device)
    compact = state.get("mesh_compact_bounds", False)
    resolution = 256

    def lattice(latent, side=args.fit_resolution):
        volume, detail = decode_geometry(codec, latent * scale + center)
        return refine_training_lattice(
            head, volume, side, compact=compact, detail=detail
        )

    records = [(row, "image") for _, row in train]
    stored_codes = None
    part_codes = {}
    teacher_spaces = {}
    if args.score_latent_targets is not None:
        side = latent_grid_size(
            state["grid_size"],
            state.get("detail_grid", False),
            state.get("super_grid", False),
            state.get("native_grid", False),
            state.get("native_latent_side", 8),
        )
        stored_codes = load_optimized_latents(
            args.score_latent_targets,
            manifest_path,
            args.checkpoint,
            records,
            side,
            device,
        )
        if args.project_teacher_rank:
            weights, priority = shape_basis_cohort_weights(
                args.project_teacher_additions, records
            )
            teacher_spaces = teacher_projection_spaces(
                encoder,
                (stored_codes - center) / scale,
                weights,
                args.project_teacher_rank,
            )
    elif args.score_latent_parts is not None:
        parts = args.score_latent_parts
        config = json.loads((parts / "configuration.json").read_text())
        if (
            config["manifest_sha256"] != file_digest(manifest_path)
            or config["geometry_sha256"] != file_digest(args.checkpoint)
            or config["view_count"] != args.view_count
            or config["mesh_coarse_displacement"] != head.coarse_displacement
        ):
            parser.error(
                "latent parts must match the dataset, checkpoint and input views"
            )
        side = latent_grid_size(
            state["grid_size"],
            state.get("detail_grid", False),
            state.get("super_grid", False),
            state.get("native_grid", False),
            state.get("native_latent_side", 8),
        )
        for position, _, row, _ in selected:
            with np.load(parts / f"{row['digest']}.npz", allow_pickle=False) as part:
                code = part["code"]
                if (
                    code.shape != (1, 32, side, side, side)
                    or not np.isfinite(code).all()
                ):
                    raise ValueError(f"Invalid fitted latent for {row['digest']}")
                part_codes[position] = torch.as_tensor(
                    code, dtype=torch.float32, device=device
                )
    else:
        probes = UniformGeometryProbes(
            args.uniform_probes,
            manifest_path,
            records,
            8192,
            device,
            reserve=args.selection_probes if args.latent_targets else 0,
            stratify=True,
        )
        targets = GridBoundaryTargets(
            args.boundary_targets,
            manifest_path,
            [row["digest"] for _, row in train],
            resolution,
            device,
        )
    pool = fixed_training_view_pool(manifest)
    selection_seed = 4927738
    report = {
        "checkpoint": str(args.checkpoint),
        "stored_latents": str(args.score_latent_targets)
        if stored_codes is not None
        else None,
        "stored_latent_parts": str(args.score_latent_parts) if part_codes else None,
        "steps": args.steps,
        "learning_rate": args.learning_rate,
        "view_count": args.view_count,
        "resolution": resolution,
        "fit_resolution": args.fit_resolution,
        "mesh_coarse_displacement": head.coarse_displacement,
        "image_subspace_rank": None if basis is None else basis.shape[1],
        "teacher_projection_rank": args.project_teacher_rank,
        "selection_probes": args.selection_probes,
        "selection_seed": selection_seed,
        "scoring_probes": args.scoring_probes,
        "rows": [],
    }
    if args.latent_targets:
        parts = args.latent_targets.with_suffix(".parts")
        parts.mkdir(parents=True, exist_ok=True)
        identity = {
            "manifest_sha256": file_digest(manifest_path),
            "geometry_sha256": file_digest(args.checkpoint),
            "uniform_sha256": file_digest(args.uniform_probes),
            "boundary_sha256": file_digest(args.boundary_targets),
            "fitting_code_sha256": file_digest(Path(__file__)),
            "steps": args.steps,
            "selection_probes": args.selection_probes,
            "learning_rate": args.learning_rate,
            "view_count": args.view_count,
            "fit_resolution": args.fit_resolution,
            "mesh_coarse_displacement": head.coarse_displacement,
        }
        if basis is not None:
            identity["image_subspace_rank"] = basis.shape[1]
        provenance = parts / "configuration.json"
        if provenance.exists():
            if json.loads(provenance.read_text()) != identity:
                raise ValueError(
                    "saved fitted latents belong to a different experiment"
                )
        else:
            write_json(provenance, identity)
        codes = []
    for position, manifest_index, row, source in selected:
        photo_ids = fixed_training_view_indices(position, pool)[: args.view_count]
        if args.latent_targets:
            part = parts / f"{row['digest']}.npz"
            if part.is_file():
                with np.load(part, allow_pickle=False) as previous:
                    saved = previous["code"]
                    scores = previous["selection_iou"].tolist()
                if codes and saved.shape != codes[0].shape:
                    raise ValueError(f"incompatible fitted latent for {source.stem}")
                codes.append(saved)
                report["rows"].append({"asset": source.stem, "selection_iou": scores})
                continue
            with np.load(args.dataset / row["file"], allow_pickle=False) as cache:
                photos = cache["images"][photo_ids]
        else:
            photos, points, truth, _ = input_and_truth(
                (
                    manifest_index,
                    row["digest"],
                    source,
                    None,
                    {},
                    False,
                    args.scoring_probes,
                    (args.dataset / row["file"], photo_ids, False),
                )
            )
        with torch.no_grad():
            images = torch.stack([image_tensor(photo) for photo in photos])[None].to(
                device
            )
            initial = encode_view_prefixes(
                encoder, images, (args.view_count,), state.get("object_frame", False)
            )[args.view_count]
        result = {"asset": source.stem, "prepared_view_indices": photo_ids.tolist()}
        variants = {"original": initial}
        if stored_codes is not None:
            best = (stored_codes[position : position + 1] - center) / scale
            if teacher_spaces:
                result["priority_training_asset"] = bool(priority[position])
                residual = (best - initial).flatten(1)
                for name, directions in teacher_spaces.items():
                    correction = (residual @ directions @ directions.T).reshape_as(
                        initial
                    )
                    variants[f"teacher_{name}"] = initial + correction
        elif part_codes:
            best = (part_codes[position] - center) / scale
        else:
            index = torch.tensor([position], device=device)
            if args.latent_targets:
                probes.stratified_generator.manual_seed(46077 + position)
                selection = probes.selection(index)
            else:
                selection_xyz = reference_uniform_points(
                    np.random.default_rng([selection_seed, manifest_index]),
                    args.selection_probes,
                )
                selection = (
                    torch.from_numpy(selection_xyz)[None].to(device),
                    torch.from_numpy(
                        contains_in_batches(Asset(source).solid, selection_xyz)
                    )[None].to(device),
                )
            best, selection_before, selection_after, trace = fit_latent(
                initial,
                lattice,
                targets,
                probes,
                index,
                selection,
                args.steps,
                args.learning_rate,
                basis,
            )
            result.update(
                selection_iou=[selection_before, selection_after], trace=trace
            )
        if args.latent_targets:
            code = (best * scale + center).detach().cpu().numpy()
            temporary = part.with_suffix(".pending")
            with temporary.open("wb") as stream:
                np.savez_compressed(
                    stream, code=code, selection_iou=result["selection_iou"]
                )
            temporary.replace(part)
            codes.append(code)
            report["rows"].append(
                {"asset": source.stem, "selection_iou": result["selection_iou"]}
            )
            if len(codes) % 10 == 0:
                print(
                    json.dumps({"fitted": len(codes), "total": len(selected)}),
                    flush=True,
                )
            continue
        with torch.no_grad():
            for name, latent in {**variants, "fitted": best}.items():
                field = lattice(latent, resolution)
                bounds = field[2] if compact else None
                ((vertices, faces),) = head.triangulate_lattice(
                    *field[:2], bounds=bounds
                )
                result[name] = measure_obj(
                    vertices.cpu().numpy(),
                    faces.cpu().numpy(),
                    points,
                    truth,
                    paired_probe_count=65536 if args.scoring_probes > 65536 else None,
                )
        report["rows"].append(result)
        write_json(args.output, report)
        print(json.dumps(result), flush=True)
    if args.latent_targets:
        archive = np.concatenate(codes)
        if len(codes) != len(train) or not np.isfinite(archive).all():
            raise ValueError(
                "fitted latents must be finite and cover every training asset"
            )
        temporary = args.latent_targets.with_suffix(".pending")
        with temporary.open("wb") as stream:
            np.savez_compressed(
                stream,
                manifest_sha256=identity["manifest_sha256"],
                geometry_sha256=identity["geometry_sha256"],
                digests=np.array([row["digest"] for _, _, row, _ in selected]),
                codes=archive,
            )
        temporary.replace(args.latent_targets)
        write_json(args.output, report)
        return
    if all(
        row[key]["watertight"]
        for row in report["rows"]
        for key in ("original", "fitted")
    ):
        report["dense_mesh_iou_means"] = [
            mean(row[key]["dense_mesh_iou"] for row in report["rows"])
            for key in ("original", "fitted")
        ]
        write_json(args.output, report)


if __name__ == "__main__":
    main()
