"""Fit continuous material plane targets from the fixed training photos and reference color."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from diagnose_material_latents import (
    expand_plane_adjustment,
    optimize_plane_adjustment,
    report_mae,
    with_planes,
)
from refine_appearance import display_rgb
from shape_codec import fixed_training_dataset, fixed_training_view_indices
from shiyan.three_d.checkpoint import load_checkpoint
from shiyan.three_d.data import TrainingDataset, file_digest, write_json
from shiyan.three_d.model import ModelConfig, Shiyan3D


VIEWS = (1, 8)


def validate_shard(path, expected_digests, expected_photos, channels, side):
    with np.load(path, allow_pickle=False) as stored:
        if (
            stored["digests"].tolist() != expected_digests
            or not np.array_equal(stored["photo_indices"], expected_photos)
            or stored["residual"].dtype != np.float16
            or stored["residual"].shape
            != (len(expected_digests), 2, 3, channels, side, side)
            or not np.isfinite(stored["residual"]).all()
            or stored["before_after_srgb_mae"].shape != (len(expected_digests), 2, 2)
            or not np.isfinite(stored["before_after_srgb_mae"]).all()
        ):
            raise ValueError(f"invalid material targets in {path}")


def fit_sample(model, sample, index, steps, side, device):
    images = sample["images"][None].to(device)
    points = sample["surface"][None].to(device)
    colors = display_rgb(sample["material"][None, :, :3].to(device))
    text = sample["tokens"][None].to(device)
    absent = torch.zeros(1, dtype=torch.bool, device=device)
    fields, scores = [], []
    for count in VIEWS:
        with torch.no_grad():
            present = torch.ones((1, count), dtype=torch.bool, device=device)
            field = model.encode(images[:, :count], present, text, absent)
            base = field if isinstance(field, torch.Tensor) else field.planes
            before = report_mae(
                display_rgb(model.material(field, points)[..., :3]), colors
            )
        fitted = optimize_plane_adjustment(
            model, field, (points, colors), steps, 81133 + index, side
        )
        stored = fitted.to(torch.float16)
        with torch.no_grad():
            tuned = with_planes(
                field, base + expand_plane_adjustment(stored.to(base.dtype), base)
            )
            after = report_mae(
                display_rgb(model.material(tuned, points)[..., :3]), colors
            )
        fields.append(stored[0].cpu().numpy())
        scores.append((before, after))
    return np.stack(fields), scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--side", type=int, default=16)
    parser.add_argument("--steps", type=int, default=70)
    parser.add_argument("--shard-size", type=int, default=25)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--asset-limit", type=int)
    args = parser.parse_args()
    if min(args.side, args.steps, args.shard_size, args.workers) < 1:
        parser.error("size, steps and worker count must be positive")
    checkpoint = load_checkpoint(args.checkpoint)
    config = ModelConfig(**checkpoint["config"])
    if getattr(config, "material_residual_side", 0) or args.side >= config.plane_size:
        parser.error(
            "target fitting requires a plain base checkpoint and a lower plane resolution"
        )
    training = fixed_training_dataset(
        TrainingDataset(
            args.dataset,
            "train",
            config,
            8,
            4096,
            ("image",),
            42,
            view_count_cycle=(8,),
        )
    )
    digests = [row["digest"] for row, _ in training.records]
    count = len(training) if args.asset_limit is None else args.asset_limit
    if not 0 < count <= len(training) or any(
        row["split"] != "train" for row, _ in training.records
    ):
        raise ValueError("the requested targets must belong to the training split")
    spec = {
        "manifest_sha256": file_digest(args.dataset / "manifest.json"),
        "appearance_sha256": file_digest(args.checkpoint),
        "side": args.side,
        "plane_channels": config.plane_channels,
        "steps": args.steps,
        "count": count,
        "shard_size": args.shard_size,
        "view_counts": list(VIEWS),
        "fixed_photo_pool": training.manifest["views"],
    }
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = args.output / "settings.json"
    if manifest.is_file() and json.loads(manifest.read_text()) != spec:
        raise ValueError("existing output uses a different target fitting recipe")
    if not manifest.is_file():
        write_json(manifest, spec)
    shards = []
    pending = []
    photos = np.asarray(
        [
            fixed_training_view_indices(index, training.manifest["views"])
            for index in range(count)
        ]
    )
    for start in range(0, count, args.shard_size):
        stop = min(count, start + args.shard_size)
        path = args.output / f"targets-{start:04d}-{stop:04d}.npz"
        shards.append((path, start, stop))
        if path.is_file():
            validate_shard(
                path,
                digests[start:stop],
                photos[start:stop],
                config.plane_channels,
                args.side,
            )
        else:
            pending.append((path, start, stop))
    if pending:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if device.type == "cuda":
            torch.cuda.set_per_process_memory_fraction(0.14)
        model = Shiyan3D(config).to(device).eval().requires_grad_(False)
        model.load_state_dict(checkpoint["model"], strict=True)
        indices = [i for _, start, stop in pending for i in range(start, stop)]
        samples = iter(
            DataLoader(
                training,
                batch_size=None,
                sampler=indices,
                num_workers=args.workers,
                multiprocessing_context="spawn",
            )
        )
        for path, start, stop in pending:
            fitted = []
            scores = []
            for index in range(start, stop):
                values, errors = fit_sample(
                    model, next(samples), index, args.steps, args.side, device
                )
                fitted.append(values)
                scores.append(errors)
            temp = path.with_suffix(".partial")
            with temp.open("wb") as stream:
                np.savez_compressed(
                    stream,
                    digests=np.array(digests[start:stop]),
                    photo_indices=photos[start:stop],
                    residual=np.stack(fitted),
                    before_after_srgb_mae=np.asarray(scores),
                )
            validate_shard(
                temp,
                digests[start:stop],
                photos[start:stop],
                config.plane_channels,
                args.side,
            )
            temp.replace(path)
            print(
                json.dumps({"completed_end_index": stop, "requested_assets": count}),
                flush=True,
            )
        if any(parameter.grad is not None for parameter in model.parameters()):
            raise ValueError("material decoder unexpectedly received gradients")
    write_json(
        args.output / "manifest.json",
        {
            **spec,
            "shards": [
                {"file": path.name, "sha256": file_digest(path), "assets": stop - start}
                for path, start, stop in shards
            ],
        },
    )
    print(json.dumps({"fitted_assets": count, "shards": len(shards)}), flush=True)


if __name__ == "__main__":
    main()
