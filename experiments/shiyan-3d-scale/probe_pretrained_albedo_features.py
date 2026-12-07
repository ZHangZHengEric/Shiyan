"""Compare RGB, native and frozen DINOv2 readouts of visible unlit base color."""

import argparse
import json
from pathlib import Path

import evaluate
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import Dinov2Model

from diagnose_view_spread import cached_assets
from object_frame import frame_objects
from prepare_visible_material_targets import visible_material_targets
from pretrained_rgb_geometry import dino_patch_features
from probe_pretrained_ray_features import fit_projection
from native_photo_albedo import (
    NativePhotoAlbedo,
    albedo_readout,
    normalize_features,
    patch_input,
)
from shape_codec import image_encoder_from_checkpoint
from shiyan.three_d.assets import Asset
from shiyan.three_d.data import file_digest, image_tensor, write_json


class AlbedoTraining(Dataset):
    def __init__(self, dataset, targets):
        self.dataset = dataset
        manifest = dataset / "manifest.json"
        self.assets = [
            row
            for row in json.loads(manifest.read_text())["assets"]
            if row["split"] == "train"
        ]
        with np.load(targets, allow_pickle=False) as archive:
            if not (
                archive["manifest_sha256"].item() == file_digest(manifest)
                and archive["train_only"].item()
                and archive["paired_visible_rays"].item()
                and archive["patch_grid"].item() == 16
            ):
                raise ValueError(
                    "expected train-only 16x16 albedo targets for this dataset"
                )
            colors = archive["albedo"]
            digests = archive["digests"].tolist()
            if len(digests) != len(set(digests)) or set(digests) != {
                row["digest"] for row in self.assets
            }:
                raise ValueError("the albedo archive and training assets must match")
            self.rows = {digest: i for i, digest in enumerate(digests)}
            self.views = archive["view_indices"]
        expected = (len(digests), self.views.shape[1], 256, 4)
        if colors.shape != expected or not np.isfinite(colors).all():
            raise ValueError("invalid albedo map array")
        self.colors = colors.reshape(*expected[:2], 16, 16, 4).transpose(0, 1, 4, 2, 3)
        self.epoch = 0

    def __len__(self):
        return len(self.assets)

    def __getitem__(self, index):
        asset = self.assets[index]
        row = self.rows[asset["digest"]]
        rng = np.random.default_rng([73891, self.epoch, index])
        slots = rng.choice(len(self.views[row]), 3, replace=False)
        with np.load(self.dataset / asset["file"], allow_pickle=False) as cache:
            photos = torch.stack(
                [
                    image_tensor(image)
                    for image in cache["images"][self.views[row, slots]]
                ]
            )
        return photos, self.colors[row, slots].astype(np.float32)


def held_out_albedo(dataset, cache_folder):
    manifest = json.loads((dataset / "manifest.json").read_text())
    sizes = manifest["image_size"]
    source = {
        Path(row["path"]).stem: Path(row["path"])
        for row in json.loads((dataset / "preparation.json").read_text())["sources"]
    }
    jobs = list(cached_assets(dataset, "val", cache_folder))
    if len(jobs) != 50 or not all(path.is_file() for _, path in jobs):
        raise ValueError("the fifty held-out photo packs must exist")
    for asset, path in jobs:
        _, _, _, _, _, (photos, _, dimensions, poses) = evaluate.read_reference(path)
        reference = Asset(source[asset])
        colors = np.stack(
            [
                visible_material_targets(reference, shape, pose, sizes, 16)[1]
                for shape, pose in zip(dimensions, poses, strict=True)
            ]
        )
        maps = torch.from_numpy(colors.astype(np.float32)).reshape(8, 16, 16, 4)
        yield (
            asset,
            torch.stack([image_tensor(im) for im in photos]),
            maps.permute(0, 3, 1, 2),
        )


@torch.no_grad()
def inputs_for_probes(encoder, dino, projection, photos, labels):
    present = torch.ones(photos.shape[:2], dtype=torch.bool, device=photos.device)
    photos, labels = frame_objects(photos, present, labels)
    pixels = photos.flatten(0, 1)
    rgb, centers = patch_input(pixels)
    raw = encoder.encoder[:-2](pixels)
    dino_features = dino_patch_features(dino, pixels)
    center, rotation, _ = projection
    reduced = F.conv2d(dino_features - center, rotation)
    features = [
        rgb,
        *[torch.cat((rgb, normalize_features(f)), dim=1) for f in (raw, reduced)],
    ]
    return features, labels.flatten(0, 1), centers


def error_sum(prediction, labels):
    valid = labels[:, 3] > 0.5
    return ((prediction - labels[:, :3]).abs().mean(dim=1) * valid).sum(), valid.sum()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("dataset", "targets", "geometry", "dino", "reference-cache", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--native-readout-output", type=Path)
    args = parser.parse_args()
    if args.output.exists() or args.epochs < 1:
        parser.error("use a new output and positive epochs")
    device = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(0.20)
    training = AlbedoTraining(args.dataset, args.targets)
    state = torch.load(args.geometry, map_location="cpu", weights_only=True)
    encoder = (
        image_encoder_from_checkpoint(state).to(device).eval().requires_grad_(False)
    )
    encoder.load_state_dict(state["encoder"])
    dino = (
        Dinov2Model.from_pretrained(args.dino, local_files_only=True)
        .to(device)
        .eval()
        .requires_grad_(False)
    )
    projection = fit_projection(dino, training, device)
    names = ("rgb_readout", "native_96_with_rgb", "dinov2_96_with_rgb")
    heads = [albedo_readout(n).to(device) for n in (6, 102, 102)]
    optimizers = [torch.optim.AdamW(head.parameters(), lr=0.001) for head in heads]
    for epoch in range(args.epochs):
        training.epoch = epoch
        batches = DataLoader(
            training,
            batch_size=6,
            shuffle=True,
            num_workers=4,
            generator=torch.Generator().manual_seed(3647 + epoch),
        )
        errors = torch.zeros(len(heads), device=device)
        support = torch.zeros((), device=device)
        for photos, truth in batches:
            features, labels, rgb = inputs_for_probes(
                encoder, dino, projection, photos.to(device), truth.to(device)
            )
            for i, (head, optimizer, values) in enumerate(
                zip(heads, optimizers, features, strict=True)
            ):
                raw = rgb + head(values)
                loss, count = error_sum(raw, labels)
                optimizer.zero_grad(set_to_none=True)
                (loss / count.clamp_min(1)).backward()
                optimizer.step()
                errors[i] += error_sum(raw.detach().clamp(0, 1), labels)[0]
            support += count
        print(
            json.dumps(
                {
                    "epoch": epoch + 1,
                    "valid_patches": int(support),
                    "training_srgb_mae": dict(
                        zip(names, (255 * errors / support).tolist(), strict=True)
                    ),
                }
            ),
            flush=True,
        )
    if args.native_readout_output:
        if args.native_readout_output.exists():
            parser.error("use a new native albedo checkpoint output")
        material = NativePhotoAlbedo()
        material.encoder.load_state_dict(encoder.encoder[:-2].state_dict())
        material.head.load_state_dict(heads[1].state_dict())
        args.native_readout_output.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "format": "native-photo-albedo-v1",
                "model": material.state_dict(),
                "geometry_source_sha256": file_digest(args.geometry),
            },
            args.native_readout_output,
        )
    rows = []
    with torch.inference_mode():
        for asset, photos, labels in held_out_albedo(
            args.dataset, args.reference_cache
        ):
            features, labels, rgb = inputs_for_probes(
                encoder,
                dino,
                projection,
                photos[None].to(device),
                labels[None].to(device),
            )
            base_error, count = error_sum(rgb, labels)
            result = [float(base_error)]
            for head, values in zip(heads, features, strict=True):
                result.append(
                    float(error_sum((rgb + head(values)).clamp(0, 1), labels)[0])
                )
            rows.append({"asset": asset, "patches": int(count), "error_sums": result})
            if len(rows) % 10 == 0:
                print(json.dumps({"evaluated": len(rows)}), flush=True)
    if len(rows) != 50:
        raise ValueError("expected all 50 independent assets")
    support = np.asarray([row["patches"] for row in rows])
    errors = np.asarray([row["error_sums"] for row in rows])
    indices = np.random.default_rng(6912).integers(50, size=(5000, 50))
    means = 255 * errors.sum(axis=0) / support.sum()
    samples = (
        255 * errors[indices].sum(axis=1) / support[indices].sum(axis=1, keepdims=True)
    )
    names = ("photo_center", *names)
    write_json(
        args.output,
        {
            "assets": len(rows),
            "patches": int(support.sum()),
            "train_assets": len(training),
            "srgb_mae": dict(zip(names, means.tolist(), strict=True)),
            "paired_pca_delta_95pct": np.quantile(
                samples[:, 3] - samples[:, 2], [0.025, 0.975]
            ).tolist(),
            "dino_weights_sha256": file_digest(args.dino / "model.safetensors"),
            "rows": rows,
        },
    )


if __name__ == "__main__":
    main()
