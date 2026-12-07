"""Fit the learned surface residual while preserving fixed-photo anchors."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from native_codec import decode_geometry
from shape_codec import (
    codec_from_checkpoint,
    encode_view_prefixes,
    fixed_training_view_indices,
    fixed_training_view_pool,
    image_encoder_from_checkpoint,
)
from shiyan.three_d.checkpoint import save_checkpoint
from shiyan.three_d.data import file_digest, image_tensor, write_json
from shiyan.three_d.mesh_head import SpatialMeshBasis, mesh_head_from_checkpoint
from train_spatial_mesh_basis import SurfaceBasisContinuation, validate_audit


def verified_view_adjustments(paths, checkpoint, teacher, names, indices):
    adjustments = {}
    for path in paths:
        report = json.loads(path.read_text())
        i = names.index(report["asset"])
        if (
            Path(report["checkpoint"]).resolve() != checkpoint.resolve()
            or Path(report["teacher"]).resolve() != teacher.resolve()
            or report["prepared_view_indices"] != indices[i]
        ):
            raise ValueError(
                "surface diagnostic must use the same checkpoints and fixed photos"
            )
        for row in report["results"]:
            case = (i, row["views"])
            new = row["best"]
            if case[1] < 2 or not new["watertight"]:
                continue
            score = min(new["dense_mesh_iou"], new["paired_mesh_iou"])
            if score >= 0.90 and (
                case not in adjustments or score > adjustments[case][0]
            ):
                adjustments[case] = (score, new)
    return adjustments


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "dataset",
        "checkpoint",
        "audit",
        "teacher",
        "output",
    ):
        parser.add_argument(f"--{name}", type=Path, required=True)
    evidence = parser.add_mutually_exclusive_group(required=True)
    evidence.add_argument("--teacher-audit", type=Path)
    evidence.add_argument("--diagnostic", type=Path, action="append")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("use a new output directory")
    source, teacher = [
        torch.load(path, map_location="cpu", weights_only=True)
        for path in (args.checkpoint, args.teacher)
    ]
    manifest_path = args.dataset / "manifest.json"
    digest = file_digest(manifest_path)
    if any(
        state.get("fixed_training_examples") != digest for state in (source, teacher)
    ):
        parser.error("both checkpoints must use this fixed-photo dataset")
    for key in ("encoder", "codec", "mesh_head"):
        if not source[key].keys() <= teacher[key].keys() or any(
            not torch.equal(value, teacher[key][name])
            for name, value in source[key].items()
            if not name.startswith("surface_offset_basis.")
        ):
            parser.error("teacher must preserve the existing geometry network")
    manifest = json.loads(manifest_path.read_text())
    train = [row for row in manifest["assets"] if row["split"] == "train"]
    preparation = json.loads((args.dataset / "preparation.json").read_text())
    names_by_digest = {
        row["digest"]: Path(row["path"]).stem for row in preparation["sources"]
    }
    names = [names_by_digest[row["digest"]] for row in train]
    pool = fixed_training_view_pool(manifest)
    indices = [fixed_training_view_indices(i, pool).tolist() for i in range(len(train))]
    resolution = source["mesh_training_resolution"]
    before, _ = validate_audit(args.audit, args.checkpoint, names, indices, resolution)
    adjustments = {}
    if args.diagnostic:
        adjustments = verified_view_adjustments(
            args.diagnostic, args.checkpoint, args.teacher, names, indices
        )
        gains = {
            i
            for i, _ in adjustments
            if before[i][0] >= 0.70
            and min(before[i][1:]) < 0.90
            and all((i, n) in adjustments for n in range(2, 9))
        }
    else:
        teacher_names = {
            row["asset"] for row in json.loads(args.teacher_audit.read_text())["rows"]
        }
        if not teacher_names <= set(names):
            parser.error("teacher audit includes an asset outside the training split")
        measured = [i for i, name in enumerate(names) if name in teacher_names]
        after, _ = validate_audit(
            args.teacher_audit,
            args.teacher,
            [names[i] for i in measured],
            [indices[i] for i in measured],
            resolution,
        )
        gains = {
            i
            for i, new in zip(measured, after, strict=True)
            if min(before[i][1:]) < 0.90 <= min(new[1:]) and new[0] >= 0.70
        }
    if not gains:
        parser.error(
            "teacher audit must contain a new all-view passing training sample"
        )

    device = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(0.24)
    torch.manual_seed(59182)
    encoder = image_encoder_from_checkpoint(source).to(device).eval()
    encoder.load_state_dict(source["encoder"])
    codec = codec_from_checkpoint(source).to(device).eval()
    codec.load_state_dict(source["codec"])
    base_head, fit_head = [
        mesh_head_from_checkpoint(state).eval() for state in (source, teacher)
    ]
    base_basis, fit_basis = (
        base_head.surface_offset_basis,
        fit_head.surface_offset_basis,
    )
    rank = len(base_basis.basis)
    teacher_base_rank = len(fit_basis.basis) // 2 if args.diagnostic else rank
    if len(fit_basis.basis) != 2 * teacher_base_rank or not torch.equal(
        base_basis.basis[:teacher_base_rank], fit_basis.basis[:teacher_base_rank]
    ):
        parser.error("teacher must append one residual grid block")
    center, scale = [value.to(device) for value in source["normalization"]]
    descriptors, use_teacher, target_views = [], [], []
    for i, row in enumerate(train):
        with np.load(args.dataset / row["file"], allow_pickle=False) as cache:
            images = torch.stack(
                [image_tensor(image) for image in cache["images"][indices[i]]]
            )[None].to(device)
        for views, code in encode_view_prefixes(
            encoder, images, range(1, 9), source["object_frame"]
        ).items():
            volume, _ = decode_geometry(codec, code * scale + center)
            descriptors.append(base_basis.descriptor(volume).cpu())
            target_view = i in gains and views > 1
            use_teacher.append(target_view)
            if target_view:
                target_views.append((i, views))
    descriptors = torch.cat(descriptors)
    target = torch.tensor(use_teacher)
    expected = fit_basis.condition(descriptors[target])[:, teacher_base_rank:].double()
    grids = fit_basis.basis[teacher_base_rank:]
    if args.diagnostic:
        settings = [adjustments[case][1] for case in target_views]
        factors = expected.new_tensor([row["factor"] for row in settings])[:, None]
        maximum = factors.max()
        reference_axes = sorted(
            {row["direction"] for row in settings if row.get("direction") is not None}
        )
        side = grids.shape[-1]
        axes = torch.linspace(-1, 1, side)
        ramps = (axes[:, None, None], axes[None, :, None], axes[None, None, :])
        extra = [torch.ones_like(grids[0])]
        extra.extend(ramps[axis].expand_as(grids[0]) for axis in reference_axes)
        grids = torch.cat((maximum * grids, torch.stack(extra)))
        coefficients = [expected.tanh() * factors / maximum]
        coefficients.append(
            expected.new_tensor([row["bias"] for row in settings])[:, None]
        )
        for axis in reference_axes:
            coefficients.append(
                expected.new_tensor(
                    [
                        row.get("tilt", 0.0) if row.get("direction") == axis else 0.0
                        for row in settings
                    ]
                )[:, None]
            )
        expected = torch.cat(coefficients, dim=1).clamp(-0.999999, 0.999999).atanh()
    new_rank = len(grids)

    # Fit the desired responses in the orthogonal complement of the stable
    # descriptors, then fold the solution into an ordinary two-layer head.
    trial_features = nn.Linear(descriptors.shape[1], 1024)
    midpoint = descriptors.mean(dim=0)
    continuation = SurfaceBasisContinuation(base_basis)
    continuation.correction = SpatialMeshBasis(new_rank, grids.shape[-1])
    continuation.correction.basis.copy_(grids)
    best = None
    for gain in (1, 3, 6, 12):
        features = nn.Linear(descriptors.shape[1], trial_features.out_features)
        features.weight.copy_(gain * trial_features.weight)
        features.bias.copy_(trial_features.bias - features.weight @ midpoint)
        activation = F.gelu(
            F.linear(
                descriptors.double(), features.weight.double(), features.bias.double()
            )
        )
        _, singular, right = torch.linalg.svd(activation[~target], full_matrices=True)
        rank_used = int((singular > singular.max() * 1e-11).sum())
        directions = right[rank_used:].T
        target_features = activation[target] @ directions
        for cutoff in (1e-5, 1e-3):
            coefficients = torch.linalg.lstsq(
                target_features, expected, rcond=cutoff, driver="gelsd"
            ).solution
            continuation.correction.condition = nn.Sequential(
                features, nn.GELU(), nn.Linear(features.out_features, new_rank)
            )
            continuation.correction.condition[2].weight.copy_(
                (directions @ coefficients).T
            )
            continuation.correction.condition[2].bias.zero_()
            weights = continuation.merged_weights(base_head)
            merged = mesh_head_from_checkpoint(
                {**source, "mesh_head": weights}
            ).surface_offset_basis
            achieved = torch.cat(
                [merged.coefficients(row[None])[:, rank:] for row in descriptors]
            )
            error = (achieved[target] - expected.tanh()).abs().max().item()
            drift = achieved[~target].abs().max().item()
            score = max(error, drift)
            if best is None or score < best[0]:
                best = (score, error, drift, gain, cutoff, weights)
    _, error, drift, gain, cutoff, weights = best
    if error > 0.015 or drift > 0.01:
        raise ValueError(
            f"unstable calibration (target error {error}, anchor error {drift})"
        )
    added = sum(v.numel() for v in weights.values()) - sum(
        v.numel() for v in source["mesh_head"].values()
    )
    output_state = {
        **source,
        "mesh_head": weights,
        "geometry_parameters": source["geometry_parameters"] + added,
    }
    args.output.mkdir(parents=True)
    save_checkpoint(args.output / "model.pt", output_state)
    report = {
        "teacher_training_assets": [names[i] for i in sorted(gains)],
        "target_prefixes": int(target.sum()),
        "protected_prefixes": int((~target).sum()),
        "max_target_coefficient_error": error,
        "max_protected_coefficient": drift,
        "feature_gain": gain,
        "solver_cutoff": cutoff,
        "geometry_parameters": output_state["geometry_parameters"],
    }
    write_json(args.output / "calibration.json", report)
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
