"""Fit a diagnostic occupancy correction from reference probes and score on fresh probes."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
from pathlib import Path
from statistics import mean

import numpy as np
import torch
import torch.nn.functional as F
import trimesh

from audit_exported_geometry import (
    contains_in_batches,
    input_and_truth,
    lattice_occupancy,
    probe_score,
)
from evaluate import reference_uniform_points
from native_codec import decode_geometry
from shape_codec import (
    codec_from_checkpoint,
    encode_view_prefixes,
    image_encoder_from_checkpoint,
    sample_volume_logits,
)
from shiyan.three_d.assets import Asset
from shiyan.three_d.data import image_tensor, write_json
from shiyan.three_d.mesh_head import mesh_head_from_checkpoint


UNIFORM_COUNT = 65536
SURFACE_COUNT = 32768
VIEWS = (1, 8)
SIDES = (16, 32, 64)


def prepare(job):
    split, audit_job = job
    images, score_points, score_truth, _ = input_and_truth(audit_job, probe_seed=83107)
    index, _, source, *_ = audit_job
    solid = Asset(source).solid
    rng = np.random.default_rng(28703 + index)
    uniform = reference_uniform_points(rng, UNIFORM_COUNT)
    surface, _ = trimesh.sample.sample_surface(solid, SURFACE_COUNT, seed=rng)
    # Surface samples give thin parts supervision without changing the uniform score.
    surface = surface + rng.normal(size=surface.shape) * rng.choice(
        [0.006, 0.02, 0.05], size=(SURFACE_COUNT, 1)
    )
    fit_points = np.concatenate((uniform, surface)).astype(np.float32)
    fit_points = np.clip(fit_points, -1, 1)
    fit_truth = contains_in_batches(solid, fit_points)
    return split, source.stem, images, fit_points, fit_truth, score_points, score_truth


def fit_residual(base, points, truth, side, iterations):
    correction = base.new_zeros((1, 1, side, side, side), requires_grad=True)
    optimizer = torch.optim.Adam([correction], lr=0.16)
    target = truth * 2 - 1
    for _ in range(iterations):
        logits = base + sample_volume_logits(correction, points)
        cost = F.softplus(-target * logits * 0.5).mean()
        # Squared differences reduce isolated edits unsupported by neighboring probes.
        smooth = sum(correction.diff(dim=axis).square().mean() for axis in (2, 3, 4))
        optimizer.zero_grad(set_to_none=True)
        (cost + 0.0002 * smooth).backward()
        optimizer.step()
        with torch.no_grad():
            correction.clamp_(-12, 12)
    return correction.detach()


def make_jobs(dataset, fixed_report, per_group):
    manifest = json.loads((dataset / "manifest.json").read_text())
    paths = {
        row["digest"]: Path(row["path"])
        for row in json.loads((dataset / "preparation.json").read_text())["sources"]
    }
    report = json.loads(fixed_report.read_text())
    if report["view_source"] != "fixed-training" or report["view_counts"][-1] != 8:
        raise ValueError("use a fixed training report that includes eight views")
    rows = {row["asset"]: row for row in report["rows"]}
    training = [
        (i, row) for i, row in enumerate(manifest["assets"]) if row["split"] == "train"
    ]
    if len(rows) != len(training):
        raise ValueError("the fixed report must cover the whole training split")
    training.sort(
        key=lambda pair: rows[paths[pair[1]["digest"]].stem]["results"][-1][
            "replayed_field_occupancy"
        ]["reference"]
    )
    dev = [
        (i, row) for i, row in enumerate(manifest["assets"]) if row["split"] == "val"
    ]
    settings = (
        manifest["image_size"],
        8,
        manifest.get("render_min_size", manifest["image_size"]),
        manifest.get("vary_camera", False),
        manifest.get("vary_aspect", False),
    )
    groups = {
        "train_low_volume": training[: len(training) // 4],
        "train_other": training[len(training) // 4 :],
        "val": dev,
    }
    for group, records in groups.items():
        rng = np.random.default_rng(12781)
        for chosen in sorted(rng.choice(len(records), per_group, replace=False)):
            index, row = records[chosen]
            source = paths[row["digest"]]
            fixed = None
            if group != "val":
                fixed = (
                    dataset / row["file"],
                    np.asarray(rows[source.stem]["prepared_view_indices"]),
                    False,
                )
            yield (
                group,
                (
                    index,
                    row["digest"],
                    source,
                    settings,
                    {},
                    False,
                    UNIFORM_COUNT,
                    fixed,
                ),
            )


@torch.no_grad()
def mesh_field_score(mesh_head, resolution, compact, volume, detail, points, truth):
    bounds = mesh_head.mesh_bounds(volume) if compact else None
    lattice = mesh_head.refined_lattice(
        volume, resolution, bounds=bounds, detail=detail
    )
    if bounds is not None:
        lattice = (*lattice, bounds)
    return probe_score(lattice_occupancy(lattice, points), truth)


def measure(
    loaded,
    codec,
    encoder,
    state,
    center,
    scale,
    device,
    iterations,
    views,
    mesh_head,
    mesh_resolution,
):
    group, asset, images, fit_points, fit_truth, score_points, score_truth = loaded
    images = torch.stack([image_tensor(photo) for photo in images])[None].to(device)
    fit, score = [
        torch.as_tensor(x, device=device)[None] for x in (fit_points, score_points)
    ]
    truth = torch.as_tensor(fit_truth, device=device, dtype=torch.float32)[None]
    entries = {}
    with torch.no_grad():
        code = encode_view_prefixes(encoder, images, views, state["object_frame"])
    compact = state.get("mesh_compact_bounds", False)
    for count in views:
        with torch.no_grad():
            volume, detail = decode_geometry(codec, code[count] * scale + center)
            base = sample_volume_logits(volume, fit)
            base_score = sample_volume_logits(volume, score)
        entry = {"base": probe_score(base_score[0].cpu().numpy() > 0, score_truth)}
        if mesh_head is not None:
            entry["mesh_base"] = mesh_field_score(
                mesh_head, mesh_resolution, compact, volume, detail, score, score_truth
            )
        for side in SIDES:
            residual = fit_residual(base, fit, truth, side, iterations)
            # Use the same two interpolation steps as the production codec for scoring.
            fine = F.interpolate(
                residual, size=volume.shape[-3:], mode="trilinear", align_corners=True
            )
            corrected = volume + fine
            prediction = sample_volume_logits(corrected, score)[0].cpu().numpy() > 0
            entry[str(side)] = probe_score(prediction, score_truth)
            if mesh_head is not None:
                entry[f"mesh_{side}"] = mesh_field_score(
                    mesh_head,
                    mesh_resolution,
                    compact,
                    corrected,
                    detail,
                    score,
                    score_truth,
                )
        entries[str(count)] = entry
    return {"group": group, "asset": asset, "views": entries}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--fixed-field-report", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--per-group", type=int, default=12)
    p.add_argument("--iterations", type=int, default=100)
    p.add_argument("--views", type=int, nargs="+", choices=VIEWS, default=VIEWS)
    p.add_argument("--mesh-resolution", type=int, choices=(128, 256))
    args = p.parse_args()
    if args.iterations < 1 or not 1 <= args.per_group <= 50:
        p.error("provide positive iteration and asset counts")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(
            0.17 if args.mesh_resolution else 0.11
        )
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    codec, encoder = [
        build(state).to(device).eval().requires_grad_(False)
        for build in (codec_from_checkpoint, image_encoder_from_checkpoint)
    ]
    codec.load_state_dict(state["codec"])
    encoder.load_state_dict(state["encoder"])
    mesh_head = None
    if args.mesh_resolution:
        mesh_head = mesh_head_from_checkpoint(state)
        if mesh_head is None:
            p.error("lattice scoring requires a learned mesh head")
        mesh_head.to(device).eval().requires_grad_(False)
    norm = [
        x.to(device)
        for x in (state.get("normalization") or (torch.zeros(1), torch.ones(1)))
    ]
    rows = []
    with ProcessPoolExecutor(
        max_workers=3, mp_context=mp.get_context("spawn")
    ) as workers:
        for item in workers.map(
            prepare, make_jobs(args.dataset, args.fixed_field_report, args.per_group)
        ):
            rows.append(
                measure(
                    item,
                    codec,
                    encoder,
                    state,
                    *norm,
                    device,
                    args.iterations,
                    args.views,
                    mesh_head,
                    args.mesh_resolution,
                )
            )
            print(
                json.dumps({"scored": len(rows), "expected": args.per_group * 3}),
                flush=True,
            )
    keys = ("base", *(str(side) for side in SIDES))
    if mesh_head is not None:
        keys += tuple(f"mesh_{key}" for key in keys)
    groups = {
        group: {
            str(count): {
                key: mean(
                    row["views"][str(count)][key]["iou"]
                    for row in rows
                    if row["group"] == group
                )
                for key in keys
            }
            for count in args.views
        }
        for group in sorted({row["group"] for row in rows})
    }
    write_json(
        args.output,
        {
            "checkpoint": str(args.checkpoint),
            "fit_iterations": args.iterations,
            "fit_count": UNIFORM_COUNT + SURFACE_COUNT,
            "score_count": UNIFORM_COUNT,
            "mesh_resolution": args.mesh_resolution,
            "groups": groups,
            "rows": rows,
        },
    )


if __name__ == "__main__":
    main()
