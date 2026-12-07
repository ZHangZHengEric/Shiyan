"""Compare additive and linear-light inverse-shading readouts on the same inputs."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from native_photo_albedo import (
    NativePhotoAlbedo,
    apply_radiometric_correction,
    normalize_features,
    patch_input,
)
from object_frame import frame_objects
from probe_pretrained_albedo_features import AlbedoTraining, error_sum, held_out_albedo
from shiyan.three_d.data import file_digest, write_json


NAMES = ("rgb", "archived_readout", "additive", "radiometric")


@torch.no_grad()
def inputs(model, photos, labels):
    present = torch.ones(photos.shape[:2], dtype=torch.bool, device=photos.device)
    photos, labels = frame_objects(photos, present, labels)
    photos = photos.flatten(0, 1)
    rgb, centers = patch_input(photos)
    features = normalize_features(model.encoder(photos))
    return torch.cat((rgb, features), dim=1), centers, labels.flatten(0, 1)


def prediction(model, values, centers):
    parameters = model.head(values)
    if model.radiometric:
        return apply_radiometric_correction(centers, parameters)
    return centers + parameters


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset", "targets", "reference-cache", "archived", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=6)
    args = parser.parse_args()
    if args.output.exists() or args.epochs < 1:
        parser.error("use a new output directory and positive epochs")
    device = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(0.14)
    training = AlbedoTraining(args.dataset, args.targets)
    archived = NativePhotoAlbedo.from_checkpoint(args.archived).to(device)
    models = [NativePhotoAlbedo(flag).to(device) for flag in (False, True)]
    for model in models:
        model.encoder.load_state_dict(archived.encoder.state_dict())
        model.encoder.requires_grad_(False)
    optimizers = [
        torch.optim.AdamW(model.head.parameters(), lr=0.001) for model in models
    ]
    args.output.mkdir(parents=True)
    for epoch in range(args.epochs):
        training.epoch = epoch
        batches = DataLoader(
            training,
            batch_size=6,
            shuffle=True,
            num_workers=4,
            generator=torch.Generator().manual_seed(3647 + epoch),
        )
        errors = torch.zeros(len(models), device=device)
        support = torch.zeros((), device=device)
        for photos, labels in batches:
            values, centers, truth = inputs(
                archived, photos.to(device), labels.to(device)
            )
            for index, (model, optimizer) in enumerate(
                zip(models, optimizers, strict=True)
            ):
                restored = prediction(model, values, centers)
                loss, count = error_sum(restored, truth)
                optimizer.zero_grad(set_to_none=True)
                (loss / count.clamp_min(1)).backward()
                optimizer.step()
                errors[index] += error_sum(restored.detach().clamp(0, 1), truth)[0]
            support += count
        print(
            json.dumps(
                {
                    "epoch": epoch + 1,
                    "valid_patches": int(support),
                    "training_mae": dict(
                        zip(NAMES[2:], (255 * errors / support).tolist(), strict=True)
                    ),
                }
            ),
            flush=True,
        )
    for name, model in zip(NAMES[2:], models, strict=True):
        torch.save(
            {
                "format": "native-photo-albedo-radiometric-v1"
                if model.radiometric
                else "native-photo-albedo-v1",
                "model": model.cpu().state_dict(),
                "source_albedo_sha256": file_digest(args.archived),
            },
            args.output / f"{name}.pt",
        )
        model.to(device).eval()
    rows = []
    with torch.inference_mode():
        for asset, photos, labels in held_out_albedo(
            args.dataset, args.reference_cache
        ):
            values, centers, truth = inputs(
                archived, photos[None].to(device), labels[None].to(device)
            )
            methods = (
                centers,
                *(
                    prediction(model, values, centers).clamp(0, 1)
                    for model in (archived, *models)
                ),
            )
            sums, counts = zip(
                *(error_sum(result, truth) for result in methods), strict=True
            )
            rows.append(
                {
                    "asset": asset,
                    "patches": int(counts[0]),
                    "error_sums": [float(v) for v in sums],
                }
            )
            if len(rows) % 10 == 0:
                print(json.dumps({"evaluated": len(rows)}), flush=True)
    all_counts = np.array([row["patches"] for row in rows])
    all_errors = np.array([row["error_sums"] for row in rows])
    sample = np.random.default_rng(6912).integers(len(rows), size=(5000, len(rows)))
    errors = (
        255
        * all_errors[sample].sum(axis=1)
        / all_counts[sample].sum(axis=1, keepdims=True)
    )
    comparisons = {
        name: np.quantile(errors[:, 3] - errors[:, index], (0.025, 0.975)).tolist()
        for index, name in ((1, NAMES[1]), (2, NAMES[2]))
    }
    write_json(
        args.output / "verified-albedo.json",
        {
            "train_assets": len(training),
            "dev_assets": len(rows),
            "patches": int(all_counts.sum()),
            "srgb_mae": dict(
                zip(
                    NAMES,
                    (255 * all_errors.sum(axis=0) / all_counts.sum()).tolist(),
                    strict=True,
                )
            ),
            "radiometric_minus_baseline_95pct": comparisons,
            "rows": rows,
        },
    )


if __name__ == "__main__":
    main()
