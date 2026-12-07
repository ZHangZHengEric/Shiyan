"""Train matched ray-depth readouts on frozen RGB and DINOv2 patch features."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader
from transformers import Dinov2Model

from object_frame import frame_objects
from photo_ray_interval_loss import photo_ray_interval_loss
from pretrained_rgb_geometry import dino_patch_features
from probe_photo_ray_features import TrainingRays, measure, validation_rays
from shape_codec import image_encoder_from_checkpoint, photo_ray_interval_head
from shiyan.three_d.data import file_digest, write_json


def normalize_features(features):
    channels = features.shape[1]
    return F.layer_norm(features.permute(0, 2, 3, 1), (channels,)).permute(0, 3, 1, 2)


def fit_projection(backbone, training, device):
    indices = np.random.default_rng(673).choice(len(training), 96, replace=False)
    sample = []
    for start in range(0, len(indices), 12):
        photos = torch.stack(
            [training[int(i)][0][0] for i in indices[start : start + 12]]
        )
        photos = photos[:, None].to(device)
        present = torch.ones(photos.shape[:2], dtype=torch.bool, device=device)
        features = dino_patch_features(backbone, frame_objects(photos, present)[:, 0])
        sample.append(features.permute(0, 2, 3, 1).flatten(0, 2))
    vectors = torch.cat(sample)
    center = vectors.mean(dim=0)
    centered = vectors - center
    spectrum, directions = torch.linalg.eigh(centered.T @ centered)
    explained = float(spectrum[-96:].sum() / spectrum.sum())
    return (
        center.reshape(1, -1, 1, 1),
        directions[:, -96:].T.reshape(96, -1, 1, 1),
        explained,
    )


def create_readouts(device):
    equal = [
        photo_ray_interval_head().to(device),
        photo_ray_interval_head().to(device),
    ]
    uncompressed = nn.Sequential(
        nn.Conv2d(384, 48, 3, padding=1), nn.GELU(), nn.Conv2d(48, 4, 1)
    ).to(device)
    return [*equal, uncompressed]


def features_for_readouts(encoder, backbone, projection, photos, target):
    present = torch.ones(photos.shape[:2], device=photos.device, dtype=torch.bool)
    photos, target = frame_objects(photos, present, target)
    pixels = photos.flatten(0, 1)
    native = encoder.encoder[:-2](pixels)
    pretrained = dino_patch_features(backbone, pixels)
    center, directions, _ = projection
    reduced = F.conv2d(pretrained - center, directions)
    inputs = [normalize_features(x) for x in (native, reduced, pretrained)]
    labels = target.flatten(0, 1)
    if any(value.shape[-2:] != labels.shape[-2:] for value in inputs):
        raise ValueError("the reference ray grid must match each readout's input")
    return inputs, labels


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("dataset", "targets", "geometry", "dino", "reference-cache", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=6)
    args = parser.parse_args()
    if args.output.exists() or args.epochs < 1:
        parser.error("use a new output and positive epochs")
    device = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(0.22)
    torch.manual_seed(73)
    training = TrainingRays(args.dataset, args.targets)
    checkpoint = torch.load(args.geometry, map_location="cpu", weights_only=True)
    if (
        not checkpoint.get("object_frame")
        or checkpoint.get("image_architecture") != "pooled"
    ):
        parser.error("the reference encoder must accept object-framed RGB")
    encoder = image_encoder_from_checkpoint(checkpoint).to(device).eval()
    encoder.load_state_dict(checkpoint["encoder"])
    encoder.requires_grad_(False)
    backbone = Dinov2Model.from_pretrained(args.dino, local_files_only=True)
    backbone = backbone.to(device).eval().requires_grad_(False)
    if backbone.config.hidden_size != 384 or backbone.config.patch_size != 14:
        parser.error("use the DINOv2 ViT-S/14 backbone")
    projection = fit_projection(backbone, training, device)
    readouts = create_readouts(device)
    optimizers = [torch.optim.AdamW(head.parameters(), lr=0.001) for head in readouts]
    names = ("native_96", "dinov2_pca_96", "dinov2_384")
    print(
        json.dumps(
            {"pca_explained_variance": projection[2], "train_assets": len(training)}
        ),
        flush=True,
    )
    for epoch in range(args.epochs):
        training.epoch = epoch
        loader = DataLoader(
            training,
            batch_size=6,
            shuffle=True,
            num_workers=4,
            generator=torch.Generator().manual_seed(3647 + epoch),
        )
        totals = torch.zeros(len(names), device=device)
        for photos, target in loader:
            with torch.no_grad():
                inputs, labels = features_for_readouts(
                    encoder, backbone, projection, photos.to(device), target.to(device)
                )
            for i, (head, optimizer, features) in enumerate(
                zip(readouts, optimizers, inputs, strict=True)
            ):
                optimizer.zero_grad(set_to_none=True)
                loss = photo_ray_interval_loss(head(features), labels)
                loss.backward()
                optimizer.step()
                totals[i] += loss.detach() * len(photos)
        print(
            json.dumps(
                {
                    "epoch": epoch + 1,
                    "loss": dict(
                        zip(names, (totals / len(training)).tolist(), strict=True)
                    ),
                }
            ),
            flush=True,
        )
    rows = []
    with torch.inference_mode():
        for photos, labels in validation_rays(args.dataset, args.reference_cache):
            inputs, targets = features_for_readouts(
                encoder,
                backbone,
                projection,
                photos[None].to(device),
                labels[None].to(device),
            )
            rows.append(
                [
                    measure(head(features), targets).tolist()
                    for head, features in zip(readouts, inputs, strict=True)
                ]
            )
            if len(rows) % 10 == 0:
                print(json.dumps({"validated": len(rows)}), flush=True)
    scores = np.asarray(rows)
    if scores.shape != (50, len(names), 6) or not np.isfinite(scores).all():
        raise ValueError(
            "the readouts need complete measurements on 50 independent assets"
        )
    totals = scores.sum(axis=0)

    def metrics(counts):
        return np.concatenate(
            (counts[..., :1] / counts[..., 1:2], counts[..., 3:] / counts[..., 2:3]),
            axis=-1,
        )

    combined = metrics(totals)
    bootstrap = np.random.default_rng(692).integers(len(rows), size=(5000, len(rows)))
    samples = metrics(scores[bootstrap].sum(axis=1))
    output = {
        "assets": len(rows),
        "train_assets": len(training),
        "epochs": args.epochs,
        "metrics": [
            "foreground_iou",
            "front_depth_mae",
            "back_depth_mae",
            "solid_thickness_mae",
        ],
        "scores": dict(zip(names, combined.tolist(), strict=True)),
        "paired_difference_vs_native_95pct": {
            name: np.quantile(
                samples[:, i] - samples[:, 0], [0.025, 0.975], axis=0
            ).T.tolist()
            for i, name in enumerate(names)
            if i
        },
        "readout_parameters": {
            name: sum(p.numel() for p in head.parameters())
            for name, head in zip(names, readouts, strict=True)
        },
        "pca_explained_variance": projection[2],
        "dino_weights_sha256": file_digest(args.dino / "model.safetensors"),
        "geometry": str(args.geometry),
        "per_asset_raw_counts": rows,
    }
    write_json(args.output, output)


if __name__ == "__main__":
    main()
