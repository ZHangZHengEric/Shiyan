"""Train comparable ray-depth readouts on frozen geometry image encoders."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

import evaluate
from diagnose_view_spread import cached_assets
from object_frame import frame_objects
from photo_ray_interval_loss import photo_ray_interval_loss
from prepare_photo_ray_intervals import ray_interval_map
from shape_codec import image_encoder_from_checkpoint
from shiyan.three_d.assets import Asset
from shiyan.three_d.data import file_digest, image_tensor, write_json


class TrainingRays(Dataset):
    def __init__(self, dataset, archive):
        self.dataset = dataset
        manifest = dataset / "manifest.json"
        self.assets = [
            row
            for row in json.loads(manifest.read_text())["assets"]
            if row["split"] == "train"
        ]
        with np.load(archive, allow_pickle=False) as data:
            if (
                data["manifest_sha256"].item() != file_digest(manifest)
                or data["target_format"].item() != "camera-ray-intervals-v1"
            ):
                raise ValueError("ray interval labels must match the prepared source")
            self.maps = data["maps"]
            keys = {
                digest: index for index, digest in enumerate(data["digests"].tolist())
            }
            self.indices = [keys[row["digest"]] for row in self.assets]
        self.epoch = 0

    def __len__(self):
        return len(self.assets)

    def __getitem__(self, index):
        rng = np.random.default_rng([7219, self.epoch, index])
        selected = rng.choice(self.maps.shape[1], 3, replace=False)
        with np.load(
            self.dataset / self.assets[index]["file"], allow_pickle=False
        ) as cache:
            pixels = cache["images"][selected]
        return (
            torch.stack([image_tensor(image) for image in pixels]),
            torch.from_numpy(
                self.maps[self.indices[index], selected].astype(np.float32)
            ),
        )


def validation_rays(dataset, ref_cache):
    manifest = json.loads((dataset / "manifest.json").read_text())
    size = manifest["image_size"]
    prepared = json.loads((dataset / "preparation.json").read_text())["sources"]
    paths = {Path(row["path"]).stem: Path(row["path"]) for row in prepared}
    jobs = list(cached_assets(dataset, "val", ref_cache))
    if not jobs or not all(cache.is_file() for _, cache in jobs):
        raise ValueError("a complete independent render cache is required")
    for name, cache in jobs:
        _, _, _, _, _, (photos, _, dimensions, cameras) = evaluate.read_reference(cache)
        mesh = Asset(paths[name]).solid
        maps = np.stack(
            [
                ray_interval_map(mesh, shape, camera, size)[0]
                for shape, camera in zip(dimensions, cameras, strict=True)
            ]
        )
        yield (
            torch.stack([image_tensor(image) for image in photos]),
            torch.from_numpy(maps),
        )


def readout_features(encoder, photos, labels, framed):
    present = torch.ones(photos.shape[:2], device=photos.device, dtype=torch.bool)
    if framed:
        photos, labels = frame_objects(photos, present, labels)
    features, _ = encoder.encode_views(photos, present)
    return features, labels.flatten(0, 1)


def measure(prediction, target):
    near, span, fill, visibility = prediction.unbind(1)
    first, last, thickness, hit_mask = target.unbind(1)
    hit = hit_mask > 0.5
    span = F.softplus(span)
    predicted_hit = visibility > 0
    return torch.stack(
        (
            (predicted_hit & hit).sum(),
            (predicted_hit | hit).sum(),
            hit.sum(),
            ((near - first).abs() * hit).sum(),
            ((near + span - last).abs() * hit).sum(),
            ((span * fill.sigmoid() - thickness).abs() * hit).sum(),
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--targets", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--reference-cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=6)
    args = parser.parse_args()
    if args.epochs < 1 or args.output.exists():
        parser.error("use a new output and a positive epoch count")
    device = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(0.16)
    training = TrainingRays(args.dataset, args.targets)
    encoders = []
    torch.manual_seed(73)
    head_args = (nn.Conv2d(96, 48, 3, padding=1), nn.GELU(), nn.Conv2d(48, 4, 1))
    initial = nn.Sequential(*head_args).state_dict()
    for path in (args.baseline, args.candidate):
        state = torch.load(path, map_location="cpu", weights_only=True)
        encoder = (
            image_encoder_from_checkpoint(state).to(device).eval().requires_grad_(False)
        )
        encoder.load_state_dict(state["encoder"])
        head = nn.Sequential(
            nn.Conv2d(96, 48, 3, padding=1), nn.GELU(), nn.Conv2d(48, 4, 1)
        ).to(device)
        head.load_state_dict(initial)
        encoders.append(
            (
                encoder,
                state.get("object_frame", False),
                head,
                torch.optim.AdamW(head.parameters(), lr=0.001),
            )
        )
    for epoch in range(args.epochs):
        training.epoch = epoch
        generator = torch.Generator().manual_seed(3647 + epoch)
        batches = DataLoader(
            training, batch_size=12, shuffle=True, num_workers=4, generator=generator
        )
        sums = torch.zeros(2, device=device)
        for photos, labels in batches:
            photos, labels = photos.to(device), labels.to(device)
            for index, (encoder, frame, head, optimizer) in enumerate(encoders):
                with torch.no_grad():
                    features, target = readout_features(encoder, photos, labels, frame)
                loss = photo_ray_interval_loss(head(features), target)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                sums[index] += loss.detach() * len(photos)
        print(
            json.dumps(
                {
                    "epoch": epoch + 1,
                    "train_assets": len(training),
                    "loss": (sums / len(training)).tolist(),
                }
            ),
            flush=True,
        )
    validation = torch.zeros(2, 6, device=device)
    count = 0
    with torch.inference_mode():
        for photos, labels in validation_rays(args.dataset, args.reference_cache):
            photos, labels = photos[None].to(device), labels[None].to(device)
            for index, (encoder, frame, head, _) in enumerate(encoders):
                features, target = readout_features(encoder, photos, labels, frame)
                validation[index] += measure(head(features), target)
            count += 1
    rows = []
    for intersection, union, hit, front, back, solid in validation.tolist():
        rows.append(
            {
                "foreground_iou": intersection / union,
                "front_mae": front / hit,
                "back_mae": back / hit,
                "solid_thickness_mae": solid / hit,
                "valid_depth_pixels": int(hit),
            }
        )
    write_json(
        args.output,
        {
            "train_assets": len(training),
            "dev_assets": count,
            "model_checkpoints": list(map(str, (args.baseline, args.candidate))),
            "readouts": rows,
        },
    )
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
