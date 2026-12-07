"""Measure the part of image-to-shape error explained by normalized object alignment."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
import multiprocessing
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from native_codec import decode_geometry
from shape_codec import (
    codec_from_checkpoint,
    encode_view_prefixes,
    image_encoder_from_checkpoint,
    iou,
    sample_volume_logits,
    uniform_probe_loss,
)
from shiyan.three_d.assets import Asset
from shiyan.three_d.data import image_tensor, render_views, write_json


def inverse_transform(points, shift, scale, yaw):
    offset = points[None] - shift[:, None]
    x, y, z = offset.unbind(dim=-1)
    cosine, sine = yaw.cos()[:, None], yaw.sin()[:, None]
    rotated = torch.stack((x * cosine + z * sine, y, -x * sine + z * cosine), dim=-1)
    return rotated / scale.reshape(len(scale), 1, -1)


def similarity_logits(volume, points, shift, scale, yaw):
    coordinates = inverse_transform(points, shift, scale, yaw)
    logits = sample_volume_logits(
        volume.expand(len(shift), -1, -1, -1, -1), coordinates
    )
    return logits.masked_fill(coordinates.abs().amax(dim=-1) > 1, -12)


def constrained_parameters(raw, starts, scalable, rotatable):
    return (
        0.24 * raw[:, :3].tanh(),
        (0.35 * raw[:, 3].tanh() * scalable).exp(),
        starts + 0.86 * raw[:, 4].tanh() * rotatable,
    )


def fit_alignments(volume, points, truth, steps):
    # Independently fit translation, scale, and four yaw starts on fitting probes.
    starts = points.new_tensor([0.0, 0.0, 0.0, math.pi / 2, math.pi, -math.pi / 2])
    scalable = points.new_tensor([0.0, 1.0, 1.0, 1.0, 1.0, 1.0])
    rotatable = points.new_tensor([0.0, 0.0, 1.0, 1.0, 1.0, 1.0])
    raw = points.new_zeros(len(starts), 5, requires_grad=True)
    optimizer = torch.optim.Adam([raw], lr=0.075)
    target = truth.expand(len(starts), -1)
    best = points.new_full((len(starts),), -1)
    snapshot = raw.detach().clone()
    for _ in range(steps + 1):
        optimizer.zero_grad(set_to_none=True)
        parameters = constrained_parameters(raw, starts, scalable, rotatable)
        prediction = similarity_logits(volume, points, *parameters)
        with torch.no_grad():
            score = iou(prediction, target)
            improved = score > best
            best = torch.maximum(score, best)
            snapshot[improved] = raw[improved]
        objective = uniform_probe_loss(prediction, target)
        objective.backward()
        optimizer.step()
    rotation = 2 + int(best[2:].argmax())
    chosen = torch.tensor([0, 1, rotation], device=points.device)
    return constrained_parameters(
        snapshot[chosen], starts[chosen], scalable[chosen], rotatable[chosen]
    )


def fit_axis_scales(volume, points, truth, parameters, steps):
    shift, scale, yaw = (part[-1:].detach() for part in parameters)
    delta = points.new_zeros(1, 3, requires_grad=True)
    optimizer = torch.optim.Adam([delta], lr=0.075)
    best_score = -1.0
    best = scale[:, None].expand_as(delta).clone()
    for _ in range(steps + 1):
        optimizer.zero_grad(set_to_none=True)
        axes = scale[:, None] * (0.35 * delta.tanh()).exp()
        prediction = similarity_logits(volume, points, shift, axes, yaw)
        with torch.no_grad():
            score = float(iou(prediction, truth[None])[0])
            if score > best_score:
                best_score = score
                best = axes.detach().clone()
        uniform_probe_loss(prediction, truth[None]).backward()
        optimizer.step()
    return shift, best, yaw


def observations(job):
    index, digest, source, settings = job
    asset = Asset(source)
    images, *_ = render_views(
        asset, np.random.default_rng([38624, int(digest[:8], 16)]), *settings
    )
    fit = (
        np.random.default_rng(74192 + index)
        .uniform(-1, 1, (8192, 3))
        .astype(np.float32)
    )
    score = (
        np.random.default_rng(28104 + index)
        .uniform(-1, 1, (16384, 3))
        .astype(np.float32)
    )
    order = np.random.default_rng(114).permutation(8)
    return (
        images[order],
        fit,
        asset.contains(fit),
        score,
        asset.contains(score),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--reference-report", type=Path)
    parser.add_argument("--axis-scale", action="store_true")
    parser.add_argument(
        "--split", choices=("val", "train", "appended-train"), default="val"
    )
    parser.add_argument(
        "--views", type=int, nargs="+", choices=range(1, 9), default=(1, 2, 8)
    )
    args = parser.parse_args()
    if (
        min(args.workers, args.steps) < 1
        or args.output.exists()
        or len(set(args.views)) != len(args.views)
    ):
        parser.error("use a new output and positive worker and step counts")
    manifest = json.loads((args.dataset / "manifest.json").read_text())
    sources = {
        r["digest"]: Path(r["path"])
        for r in json.loads((args.dataset / "preparation.json").read_text())["sources"]
    }
    settings = (
        manifest["image_size"],
        8,
        manifest.get("render_min_size", manifest["image_size"]),
        manifest.get("vary_camera", False),
        manifest.get("vary_aspect", False),
    )
    indexed = list(enumerate(manifest["assets"]))
    if args.split == "appended-train":
        count = manifest.get("new_train_assets", 0)
        if not 0 < count < len(indexed):
            parser.error("the manifest must identify an appended training cohort")
        selected = indexed[-count:]
        if any(row["split"] != "train" for _, row in selected):
            parser.error("appended rows must all belong to the training split")
    else:
        selected = [
            (index, row) for index, row in indexed if row["split"] == args.split
        ]
    jobs = [(i, r["digest"], sources[r["digest"]], settings) for i, r in selected]
    if not jobs:
        parser.error("the selected split is empty")
    expected = {}
    if args.reference_report is not None:
        archive = json.loads(args.reference_report.read_text())
        if (
            archive["view_source"] != "held-out"
            or archive.get("reference_cameras")
            or archive.get("geometry_calibration")
            or archive.get("held_out_elevation_degrees") is not None
            or Path(archive["geometry_checkpoint_path"]).resolve()
            != args.checkpoint.resolve()
        ):
            parser.error(
                "reference report must use the same raw held-out geometry checkpoint and view settings"
            )
        expected = {
            row["asset"]: {entry["views"]: entry for entry in row["results"]}
            for row in archive["assets"]
        }
        if {job[2].stem for job in jobs} != set(expected) or any(
            not set(args.views).issubset(counts) for counts in expected.values()
        ):
            parser.error(
                "reference report must cover all requested assets and view counts"
            )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.22)
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    encoder = (
        image_encoder_from_checkpoint(state).to(device).eval().requires_grad_(False)
    )
    encoder.load_state_dict(state["encoder"])
    codec = codec_from_checkpoint(state).to(device).eval().requires_grad_(False)
    codec.load_state_dict(state["codec"])
    center, scale = state.get("normalization") or (torch.zeros(1), torch.ones(1))
    center, scale = center.to(device), scale.to(device)
    counts = args.views
    rows = []
    with ProcessPoolExecutor(
        max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        for (_, _, source, _), (rgb, fit, fit_truth, score, score_truth) in zip(
            jobs, pool.map(observations, jobs), strict=True
        ):
            views = torch.stack([image_tensor(x) for x in rgb])[None].to(device)
            fit, fit_truth = (
                torch.from_numpy(fit).to(device),
                torch.from_numpy(fit_truth).to(device),
            )
            score, score_truth = (
                torch.from_numpy(score).to(device),
                torch.from_numpy(score_truth).to(device),
            )
            asset = {"asset": source.stem, "views": {}}
            with torch.no_grad():
                codes = encode_view_prefixes(
                    encoder, views, counts, state.get("object_frame", False)
                )
            for count in counts:
                with torch.no_grad():
                    volume, _ = decode_geometry(codec, codes[count] * scale + center)
                    unaligned = float(
                        iou(
                            sample_volume_logits(volume, score[None]), score_truth[None]
                        )[0]
                    )
                if expected:
                    original = expected[source.stem][count]
                    if (
                        original["uniform_occupancy"]["reference"]
                        != int(score_truth.sum())
                        or abs(unaligned - original["uniform_iou"]) > 1e-5
                    ):
                        raise ValueError(
                            f"{source.stem}: unaligned score does not reproduce the reference"
                        )
                parameters = fit_alignments(volume, fit, fit_truth, args.steps)
                with torch.no_grad():
                    values = (
                        iou(
                            similarity_logits(volume, score, *parameters),
                            score_truth.expand(3, -1),
                        )
                        .cpu()
                        .tolist()
                    )
                    asset["views"][str(count)] = {
                        "unaligned": unaligned,
                        "translation": values[0],
                        "translation_scale": values[1],
                        "translation_scale_yaw": values[2],
                        "last_shift": parameters[0][-1].cpu().tolist(),
                        "last_scale": float(parameters[1][-1]),
                        "last_yaw_degrees": float(parameters[2][-1].rad2deg()),
                    }
                if args.axis_scale:
                    axes = fit_axis_scales(
                        volume, fit, fit_truth, parameters, args.steps
                    )
                    with torch.no_grad():
                        asset["views"][str(count)]["translation_axis_scale_yaw"] = (
                            float(
                                iou(
                                    similarity_logits(volume, score, *axes),
                                    score_truth[None],
                                )[0]
                            )
                        )
            rows.append(asset)
            if len(rows) % 10 == 0 or len(rows) == len(jobs):
                print(
                    json.dumps({"evaluated": len(rows), "total": len(jobs)}), flush=True
                )
    summary = {}
    for count in counts:
        values = [r["views"][str(count)] for r in rows]
        fields = [
            "unaligned",
            "translation",
            "translation_scale",
            "translation_scale_yaw",
        ]
        if args.axis_scale:
            fields.append("translation_axis_scale_yaw")
        summary[str(count)] = {name: mean(r[name] for r in values) for name in fields}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(
        args.output,
        {
            "checkpoint": str(args.checkpoint),
            "split": args.split,
            "reference_report": str(args.reference_report)
            if args.reference_report
            else None,
            "fit_uses_reference_occupancy": True,
            "summary": summary,
            "assets": rows,
        },
    )
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
