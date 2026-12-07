"""Measure base-color capacity with a frozen material decoder and independent surface samples."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import json
import multiprocessing
from pathlib import Path
from statistics import mean

import numpy as np
import torch
from torch.nn import functional as F

from diagnose_view_fusion import cached_input, cached_tasks
from evaluate import reference_material_surface
from refine_appearance import display_rgb
from shiyan.three_d.assets import Asset
from shiyan.three_d.checkpoint import load_checkpoint
from shiyan.three_d.data import image_tensor
from shiyan.three_d.model import ModelConfig, Shiyan3D, text_tokens


COUNTS = (1, 8)


def surface_case(task):
    job, cache = task
    index, _, path, _ = job
    rgb, _, _, _ = cached_input(cache)
    asset = Asset(path)
    fit = reference_material_surface(asset, 771_213 + index)
    score = reference_material_surface(asset, 28104 + index)
    return rgb, fit, score


def report_mae(predicted, target):
    return float((predicted - target).abs().mean() * 255)


def with_planes(field, values):
    return values if isinstance(field, torch.Tensor) else replace(field, planes=values)


def expand_plane_adjustment(adjustment, base):
    if adjustment.shape == base.shape:
        return adjustment
    return F.interpolate(
        adjustment.flatten(0, 1),
        size=base.shape[-2:],
        mode="bilinear",
        align_corners=True,
    ).reshape_as(base)


def optimize_plane_adjustment(model, field, fit, steps, seed, side):
    fitting_points, fitting_color = fit
    base = field if isinstance(field, torch.Tensor) else field.planes
    if side is not None and side >= min(base.shape[-2:]):
        raise ValueError(
            "a coarse plane side must be smaller than the native resolution"
        )
    shape = (*base.shape[:-2], side, side) if side else base.shape
    adjustment = base.new_zeros(shape, requires_grad=True)

    optimizer = torch.optim.Adam([adjustment], lr=0.025)
    generator = torch.Generator(device=base.device).manual_seed(seed)
    for _ in range(steps):
        selected = torch.randperm(
            fitting_points.shape[1], generator=generator, device=base.device
        )[:1536]
        diff = expand_plane_adjustment(adjustment, base)
        color = model.material(
            with_planes(field, base + diff), fitting_points[:, selected]
        )
        error = (display_rgb(color[..., :3]) - fitting_color[:, selected]).abs().mean()
        loss = error + 0.004 * diff.square().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    if not torch.isfinite(adjustment).all():
        raise ValueError("material fitting produced nonfinite planes")
    return adjustment.detach()


def fit_planes(model, field, fit, score, steps, seed, side):
    scoring_points, scoring_color = score
    base = field if isinstance(field, torch.Tensor) else field.planes
    diff = expand_plane_adjustment(
        optimize_plane_adjustment(model, field, fit, steps, seed, side), base
    )
    with torch.no_grad():
        fitted = model.material(with_planes(field, base + diff), scoring_points)
        fitted_mae = report_mae(display_rgb(fitted[..., :3]), scoring_color)
    return fitted_mae, float(diff.square().mean().sqrt())


def fit_material(model, field, fit, score, steps, seed, sides):
    fitting_points, fitting_color = fit
    scoring_points, scoring_color = score
    with torch.no_grad():
        recorded_fit = display_rgb(model.material(field, fitting_points)[..., :3])
        recorded = display_rgb(model.material(field, scoring_points)[..., :3])
        bias = (fitting_color - recorded_fit).median(dim=1).values[:, None]
        base_mae = report_mae(recorded, scoring_color)
        bias_mae = report_mae((recorded + bias).clamp(0, 1), scoring_color)
    fitted_mae, rms = fit_planes(model, field, fit, score, steps, seed, None)
    result = {
        "base_srgb_mae": base_mae,
        "rgb_bias_srgb_mae": bias_mae,
        "plane_fit_srgb_mae": fitted_mae,
        "plane_adjustment_rms": rms,
    }
    for side in sides:
        result[f"plane_{side}_fit_srgb_mae"], _ = fit_planes(
            model, field, fit, score, steps, seed, side
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--reference-report", type=Path, required=True)
    parser.add_argument("--reference-cache", type=Path, required=True)
    parser.add_argument("--coverage-report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--assets-per-split", type=int, default=12)
    parser.add_argument("--steps", type=int, default=70)
    parser.add_argument("--plane-side", type=int, action="append", default=[])
    args = parser.parse_args()
    if (
        args.output.exists()
        or min(args.workers, args.assets_per_split, args.steps, *args.plane_side) < 1
    ):
        parser.error("choose a new output and positive case counts")

    manifest = json.loads((args.dataset / "manifest.json").read_text())
    sources = {
        row["digest"]: Path(row["path"])
        for row in json.loads((args.dataset / "preparation.json").read_text())[
            "sources"
        ]
    }
    settings = (
        manifest["image_size"],
        8,
        manifest["render_min_size"],
        manifest["vary_camera"],
        manifest["vary_aspect"],
    )
    coverage = json.loads(args.coverage_report.read_text())
    report = json.loads(args.reference_report.read_text())
    if (
        report["appearance_checkpoint"] != str(args.checkpoint)
        or report["color_calibration"]
    ):
        raise ValueError("the archived raw material report must match this checkpoint")
    expected = {row["asset"]: row for row in report["assets"]}
    lookup = {
        sources[row["digest"]].stem: (i, row, sources[row["digest"]], settings)
        for i, row in enumerate(manifest["assets"])
    }
    jobs = []
    for split in ("train", "val"):
        ordered = sorted(
            coverage[split]["rows"], key=lambda r: (r["best_reference_iou"], r["asset"])
        )
        if len(ordered) < args.assets_per_split:
            raise ValueError(f"coverage report is too small for {split}")
        for i in range(args.assets_per_split):
            position = len(ordered) * (2 * i + 1) // (2 * args.assets_per_split)
            job = lookup[ordered[position]["asset"]]
            if job[1]["split"] != split:
                raise ValueError("asset split mismatch")
            jobs.append(job)
    cached = list(cached_tasks(jobs, args.reference_cache))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.14)
    checkpoint = load_checkpoint(args.checkpoint)
    model = (
        Shiyan3D(ModelConfig(**checkpoint["config"]))
        .to(device)
        .eval()
        .requires_grad_(False)
    )
    model.load_state_dict(checkpoint["model"], strict=True)
    tokens = text_tokens("", model.config.text_bytes).to(device)[None]
    absent = torch.zeros(1, device=device, dtype=torch.bool)
    order = np.random.default_rng(114).permutation(8)
    rows = []

    def targets(samples):
        points, material = samples
        points = torch.as_tensor(points, dtype=torch.float32, device=device)[None]
        linear_rgb = torch.as_tensor(
            material[:, :3], dtype=torch.float32, device=device
        )[None]
        return points, display_rgb(linear_rgb)

    with ProcessPoolExecutor(
        max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        for job, case in zip(
            jobs, pool.map(surface_case, zip(jobs, cached, strict=True)), strict=True
        ):
            i, row, path, _ = job
            rgb, fitting, scoring = case
            images = torch.stack([image_tensor(rgb[n]) for n in order])[None].to(device)
            fit, score = targets(fitting), targets(scoring)
            summary = {}
            for count in COUNTS:
                with torch.no_grad():
                    present = torch.ones((1, count), dtype=torch.bool, device=device)
                    field = model.encode(images[:, :count], present, tokens, absent)
                result = fit_material(
                    model, field, fit, score, args.steps, 61813 + i, args.plane_side
                )
                archived = expected[path.stem]["results"][count - 1][
                    "base_color_srgb_mae_255"
                ]
                if abs(result["base_srgb_mae"] - archived) > 0.017:
                    raise ValueError(
                        f"raw material reconstruction differs for {path.stem}, {count} views"
                    )
                summary[str(count)] = result
            rows.append({"asset": path.stem, "split": row["split"], "views": summary})
            print(f"fitted {len(rows)}/{len(jobs)}", flush=True)
    if any(p.grad is not None for p in model.parameters()):
        raise ValueError("the frozen material decoder must not receive gradients")
    metrics = ("base_srgb_mae", "rgb_bias_srgb_mae", "plane_fit_srgb_mae")
    metrics += tuple(f"plane_{side}_fit_srgb_mae" for side in args.plane_side)
    aggregate = {
        split: {
            str(n): {
                m: mean(r["views"][str(n)][m] for r in rows if r["split"] == split)
                for m in metrics
            }
            for n in COUNTS
        }
        for split in ("train", "val")
    }
    result = {"steps": args.steps, "assets": rows, "summary": aggregate}
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(json.dumps(aggregate, indent=2))


if __name__ == "__main__":
    main()
