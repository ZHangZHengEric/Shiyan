"""Tune a one-view latent residual without changing multiview mesh predictions."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from grid_boundary_supervision import GridBoundaryTargets
from native_codec import decode_geometry
from shape_codec import (
    codec_from_checkpoint,
    encode_view_prefixes,
    fixed_training_view_indices,
    fixed_training_view_pool,
    image_encoder_from_checkpoint,
    refine_training_lattice,
    retention_conditioning,
    same_checkpoint_value,
    sample_mesh_lattice,
    stratified_probe_loss,
)
from shiyan.three_d.checkpoint import save_checkpoint
from shiyan.three_d.data import file_digest, image_tensor
from shiyan.three_d.mesh_head import mesh_head_from_checkpoint
from uniform_geometry_probes import UniformGeometryProbes


def observed_singles(path, checkpoint, fixed_views):
    report = json.loads(path.read_text())
    rows = {row["asset"]: row for row in report["rows"]}
    if (
        report["split"] != "train"
        or report["view_source"] != "fixed-training"
        or Path(report["geometry_checkpoint"]).resolve() != checkpoint.resolve()
        or not 0 < report.get("paired_probe_count", 0) < report["dense_probe_count"]
        or rows.keys() != fixed_views.keys()
        or len(rows) != len(report["rows"])
    ):
        raise ValueError("use a paired fixed-photo mesh audit for this checkpoint")
    singles = {}
    for name, row in rows.items():
        first = row["results"][0]
        if row["prepared_view_indices"] != fixed_views[name] or first["views"] != 1:
            raise ValueError(f"unexpected fixed-photo audit for {name}")
        singles[name] = (
            min(first["dense_mesh_iou"], first["paired_mesh_iou"])
            if first["watertight"]
            else 0.0
        )
    return singles, report["mesh_coarse_displacement"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "dataset",
        "checkpoint",
        "audit",
        "teacher",
        "teacher-audit",
        "uniform",
        "interior",
        "boundary",
        "output",
    ):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument("--learning-rate", type=float, default=0.00015)
    parser.add_argument("--selection-points", type=int, default=262144)
    args = parser.parse_args()
    if (
        args.output.exists()
        or min(args.steps, args.selection_points) < 1
        or not 0 < args.learning_rate < np.inf
    ):
        parser.error("use a new output directory and positive training settings")

    base = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    teacher = torch.load(args.teacher, map_location="cpu", weights_only=True)
    if base.get("single_view_context") or not same_checkpoint_value(
        retention_conditioning(base), retention_conditioning(teacher)
    ):
        parser.error(
            "use two compatible checkpoints without a preexisting one-view residual"
        )
    manifest_path = args.dataset / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if base.get("fixed_training_examples") != file_digest(manifest_path):
        parser.error("checkpoints must come from the fixed training dataset")
    train = [(row, None) for row in manifest["assets"] if row["split"] == "train"]
    sources = {
        row["digest"]: Path(row["path"]).stem
        for row in json.loads((args.dataset / "preparation.json").read_text())[
            "sources"
        ]
    }
    names = [sources[row["digest"]] for row, _ in train]
    pool = fixed_training_view_pool(manifest)
    fixed = {
        name: fixed_training_view_indices(i, pool).tolist()
        for i, name in enumerate(names)
    }
    scores, coarse_displacement = observed_singles(args.audit, args.checkpoint, fixed)
    teacher_scores, teacher_coarse_displacement = observed_singles(
        args.teacher_audit, args.teacher, fixed
    )
    preserved = [i for i, name in enumerate(names) if scores[name] >= 0.70]
    targets = [
        i for i, name in enumerate(names) if scores[name] < 0.70 <= teacher_scores[name]
    ]
    if not preserved or not targets:
        parser.error(
            "this experiment needs preserved singles and a teacher for a failed single"
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.27)
    encoder = (
        image_encoder_from_checkpoint({**base, "single_view_context": True})
        .to(device)
        .eval()
    )
    residual = encoder.single_view_context
    missing, unexpected = encoder.load_state_dict(base["encoder"], strict=False)
    if unexpected or set(missing) != {
        f"single_view_context.{key}" for key in residual.state_dict()
    }:
        raise ValueError("cannot add a residual to the supplied image encoder")
    encoder.requires_grad_(False)
    residual.requires_grad_(True)

    codecs, heads = [], []
    for state, coarse in (
        (base, coarse_displacement),
        (teacher, teacher_coarse_displacement),
    ):
        codec = codec_from_checkpoint(state).to(device).eval().requires_grad_(False)
        codec.load_state_dict(state["codec"])
        codecs.append(codec)
        heads.append(
            mesh_head_from_checkpoint(state, coarse_displacement=coarse)
            .to(device)
            .eval()
            .requires_grad_(False)
        )
    center, scale = (value.to(device) for value in base["normalization"])
    resolution = base["mesh_training_resolution"]
    compact = base.get("mesh_compact_bounds", False)
    probes = UniformGeometryProbes(
        args.uniform,
        manifest_path,
        train,
        16384,
        device,
        reserve=args.selection_points,
        stratify=True,
        interior_path=args.interior,
    )
    boundary = GridBoundaryTargets(
        args.boundary,
        manifest_path,
        [row["digest"] for row, _ in train],
        resolution,
        device,
    )

    with torch.no_grad():
        latents = []
        for (row, _), name in zip(train, names, strict=True):
            with np.load(args.dataset / row["file"], allow_pickle=False) as cache:
                image = image_tensor(cache["images"][fixed[name][0]])[None, None].to(
                    device
                )
            latents.append(
                encode_view_prefixes(encoder, image, (1,), base["object_frame"])[1]
            )
        latent = torch.cat(latents)
        corrected_sites = {}
        for index in targets:
            points, sdf = boundary.world_points(torch.tensor([index], device=device))
            outputs = []
            for codec, head in zip(codecs, heads, strict=True):
                volume, detail = decode_geometry(
                    codec, latent[index : index + 1] * scale + center
                )
                bounds = head.mesh_bounds(volume) if compact else None
                field = head.refined_lattice(
                    volume, resolution, bounds=bounds, detail=detail
                )
                lattice = (*field, bounds) if compact else field
                outputs.append(sample_mesh_lattice(lattice, points))
            truth = sdf < 0
            corrected = ((outputs[0] > 0) != truth) & ((outputs[1] > 0) == truth)
            if not corrected.any():
                raise ValueError(
                    f"teacher fixes no true training sites for {names[index]}"
                )
            agrees = (outputs[1] > 0) == truth
            weight = agrees * (1 + 7 * corrected)
            corrected_sites[index] = (
                points,
                (outputs[1] / 0.5).tanh(),
                weight,
                int(corrected.sum()),
            )

    @torch.no_grad()
    def selection_score():
        scores = []
        for index in targets:
            code = residual(latent[index : index + 1])
            volume, detail = decode_geometry(codecs[0], code * scale + center)
            bounds = heads[0].mesh_bounds(volume) if compact else None
            field = heads[0].refined_lattice(
                volume, resolution, bounds=bounds, detail=detail
            )
            lattice = (*field, bounds) if compact else field
            points, truth = probes.selection(torch.tensor([index], device=device))
            occupied = torch.cat(
                [
                    sample_mesh_lattice(lattice, chunk) > 0
                    for chunk in points.split(32768, dim=1)
                ],
                dim=1,
            )
            scores.append(
                (
                    (occupied & truth).sum() / (occupied | truth).sum().clamp_min(1)
                ).item()
            )
        return float(np.mean(scores))

    args.output.mkdir(parents=True)
    optimizer = torch.optim.AdamW(residual.parameters(), lr=args.learning_rate)
    stable = latent[preserved]
    trace = []
    initial_score = best_score = selection_score()
    best_step = 0
    best = {key: value.clone() for key, value in residual.state_dict().items()}
    for step in range(args.steps):
        index = targets[step % len(targets)]
        code = residual(latent[index : index + 1])
        volume, detail = decode_geometry(codecs[0], code * scale + center)
        lattice = refine_training_lattice(
            heads[0], volume, resolution, compact=compact, detail=detail
        )
        query, fraction = probes.draw_stratified(
            torch.tensor([index], device=device), 4096
        )
        logits = sample_mesh_lattice(lattice, query)
        transfer_points, expected, weight, _ = corrected_sites[index]
        transfer = F.smooth_l1_loss(
            (sample_mesh_lattice(lattice, transfer_points) / 0.5).tanh(),
            expected,
            beta=0.1,
            reduction="none",
        )
        transfer = (transfer * weight).sum() / weight.sum()
        keep = stable[(torch.arange(8, device=device) + 8 * step) % len(stable)]
        stability = (residual(keep) - keep).square().mean()
        loss = (
            0.25 * stratified_probe_loss(logits, 4096, fraction)
            + transfer
            + 0.5 * stability
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step == 0 or (step + 1) % 10 == 0 or step + 1 == args.steps:
            heldout = selection_score()
            if heldout > best_score:
                best_score = heldout
                best_step = step + 1
                best = {
                    key: value.clone() for key, value in residual.state_dict().items()
                }
            record = {
                "step": step + 1,
                "loss": loss.item(),
                "transfer": transfer.item(),
                "latent_stability": stability.item(),
                "selection_iou": heldout,
            }
            trace.append(record)
            print(json.dumps(record), flush=True)

    residual.load_state_dict(best)
    added = sum(p.numel() for p in residual.parameters())
    save_checkpoint(
        args.output / "model.pt",
        {
            **base,
            "encoder": encoder.state_dict(),
            "single_view_context": True,
            "mesh_coarse_displacement": coarse_displacement,
            "geometry_parameters": base["geometry_parameters"] + added,
        },
    )
    (args.output / "training.json").write_text(
        json.dumps(
            {
                "checkpoint": str(args.checkpoint),
                "teacher": str(args.teacher),
                "preserved_single_assets": len(preserved),
                "teacher_sites": {
                    names[i]: data[3] for i, data in corrected_sites.items()
                },
                "selection_points": args.selection_points,
                "initial_selection_iou": initial_score,
                "best_selection_iou": best_score,
                "best_step": best_step,
                "added_parameters": added,
                "trace": trace,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
