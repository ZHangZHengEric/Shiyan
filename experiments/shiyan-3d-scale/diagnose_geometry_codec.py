"""Compare sampled ground-truth grids and mesh-conditioned codecs at official probes."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from evaluate import occupancy_iou
from shape_codec import (
    ImageShapeEncoder,
    codec_from_checkpoint,
    image_encoder_from_checkpoint,
    sample_volume_logits,
)
from shiyan.three_d.assets import Asset
from shiyan.three_d.model import device_for


def probes(job):
    index, source = job
    points = (
        np.random.default_rng(28104 + index)
        .uniform(-1, 1, (16384, 3))
        .astype(np.float32)
    )
    return points, Asset(source).contains(points)


def load_grid(path):
    with np.load(path, allow_pickle=False) as data:
        side = round(len(data["points"]) ** (1 / 3))
        axis = np.linspace(-1, 1, side)
        grid = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), axis=-1)
        if not np.allclose(data["points"], grid.reshape(-1, 3)):
            raise ValueError(f"{path} is not a regular XYZ grid")
        volumes = {
            digest: torch.from_numpy(row).view(1, 1, side, side, side)
            for digest, row in zip(
                data["digests"].tolist(), data["occupied"], strict=True
            )
        }
    return side, volumes


def image_projection(checkpoint, device):
    encoder = image_encoder_from_checkpoint(checkpoint)
    if not isinstance(encoder, ImageShapeEncoder) or any(
        module is not None
        for module in (
            encoder.patch_refinement,
            encoder.latent_adapter,
            encoder.fusion,
            encoder.confidence,
            encoder.surface_lift,
            encoder.ray_fusion,
            encoder.fine_image,
        )
    ):
        raise ValueError("image subspace requires a pooled encoder with mean fusion")
    encoder.load_state_dict(checkpoint["encoder"])
    final = encoder.project[-1]
    directions = final.weight.T
    if encoder.shape_basis is not None:
        directions = torch.cat((directions, encoder.shape_basis.basis))
    directions = directions.to(device, dtype=torch.float64)
    # Keep only nonzero singular directions even if two branches share directions.
    singular, vectors = torch.linalg.eigh(directions @ directions.T)
    active = singular > singular.max() * 1e-9
    basis = directions.T @ vectors[:, active]
    basis = (basis / singular[active].sqrt()).float().contiguous()
    offset = final.bias.to(device)
    center, scale = checkpoint.get("normalization") or (torch.zeros(1), torch.ones(1))
    return basis, offset, center.to(device), scale.to(device)


def project_geometry(code, projection):
    basis, offset, center, scale = projection
    normalized = (code - center) / scale
    residual = normalized.flatten(1) - offset
    projected = (residual @ basis @ basis.T + offset).reshape_as(code)
    return projected * scale + center, float(
        (normalized.flatten(1) - projected.flatten(1)).square().mean()
    )


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--grid", type=Path, action="append", required=True)
    parser.add_argument("--checkpoint", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--check-image-subspace", action="store_true")
    parser.add_argument("--split", choices=("all", "train", "val"), default="all")
    parser.add_argument("--reference-report", type=Path)
    args = parser.parse_args()
    device = device_for(args.device)
    manifest = json.loads((args.dataset / "manifest.json").read_text())
    sources = {
        row["digest"]: Path(row["path"])
        for row in json.loads((args.dataset / "preparation.json").read_text())[
            "sources"
        ]
    }
    grids = dict(load_grid(path) for path in args.grid)
    if len(grids) != len(args.grid):
        parser.error("each grid must have a different resolution")
    codecs = {}
    for path in args.checkpoint:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        codec = codec_from_checkpoint(checkpoint)
        codec.load_state_dict(checkpoint["codec"])
        codecs[f"codec:{path.parent.name}"] = (
            checkpoint["grid_size"],
            codec.to(device).eval(),
            image_projection(checkpoint, device) if args.check_image_subspace else None,
        )
    assets = [
        (index, row)
        for index, row in enumerate(manifest["assets"])
        if args.split == "all" or row["split"] == args.split
    ]
    jobs = [(index, sources[row["digest"]]) for index, row in assets]
    if not jobs:
        parser.error("the selected split contains no assets")
    reference_counts = {}
    if args.reference_report:
        report = json.loads(args.reference_report.read_text())
        if report["view_source"] != "held-out" or report.get("reference_cameras"):
            parser.error(
                "reference report must use the standard independent evaluation"
            )
        reference_counts = {
            row["asset"]: row["results"][0]["uniform_occupancy"]["reference"]
            for row in report["assets"]
        }
        if {source.stem for _, source in jobs} != set(reference_counts):
            parser.error("reference report must cover exactly the selected assets")
    rows = []
    with ProcessPoolExecutor(
        max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        for index, ((_, entry), (points, expected)) in enumerate(
            zip(assets, pool.map(probes, jobs), strict=True), start=1
        ):
            digest = entry["digest"]
            grid_inputs = {
                side: volumes[digest].to(device=device, dtype=torch.float32)
                for side, volumes in grids.items()
            }
            fields = {
                f"grid:{side}": labels - 0.5 for side, labels in grid_inputs.items()
            }
            projection_mse = {}
            for name, (side, codec, projection) in codecs.items():
                code = codec.encode(grid_inputs[side])
                fields[name] = codec.decode(code)
                if projection is not None:
                    projected, error = project_geometry(code, projection)
                    fields[f"image-subspace:{name}"] = codec.decode(projected)
                    projection_mse[name] = error
            coordinates = torch.from_numpy(points)[None].to(device)
            name = sources[digest].stem
            count = int(expected.sum())
            if reference_counts and count != reference_counts[name]:
                raise ValueError(
                    f"{name}: occupancy does not match the evaluation probes"
                )
            scores = {
                name: occupancy_iou(
                    sample_volume_logits(field, coordinates)[0].cpu().numpy() > 0,
                    expected,
                )
                for name, field in fields.items()
            }
            rows.append(
                {
                    "digest": digest,
                    "asset": name,
                    "split": entry["split"],
                    "reference_points": count,
                    "iou": scores,
                    **(
                        {"image_subspace_mse": projection_mse} if projection_mse else {}
                    ),
                }
            )
            if index % 100 == 0 or index == len(jobs):
                print(json.dumps({"evaluated": index, "total": len(jobs)}), flush=True)
    summary = {}
    for split in ("train", "val"):
        subset = [row for row in rows if row["split"] == split]
        if not subset:
            continue
        summary[split] = {}
        for name in rows[0]["iou"]:
            scores = [
                row["iou"][name] for row in subset if row["iou"][name] is not None
            ]
            summary[split][name] = {
                "scored": len(scores),
                "mean": mean(scores),
                "meeting_0_9": sum(score >= 0.9 for score in scores),
            }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(
            {
                "summary": summary,
                "assets": rows,
                "reference_report": str(args.reference_report)
                if args.reference_report
                else None,
                **(
                    {
                        "image_subspace_rank": {
                            name: projection[0].shape[1]
                            for name, (_, _, projection) in codecs.items()
                        }
                    }
                    if args.check_image_subspace
                    else {}
                ),
            },
            indent=2,
        )
        + "\n"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
