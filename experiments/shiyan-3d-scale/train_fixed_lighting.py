"""Fit camera-relative lighting from RGB using fixed-photo reference offsets."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from shiyan.three_d.checkpoint import save_checkpoint
from shiyan.three_d.data import file_digest, image_tensor, write_json


class PhotoLighting(nn.Module):
    def __init__(self):
        super().__init__()
        layers = []
        for cin, cout in zip((3, 24, 48, 64), (24, 48, 64, 96), strict=True):
            layers.extend(
                (
                    nn.Conv2d(cin, cout, 3, stride=2, padding=1),
                    nn.GroupNorm(8, cout),
                    nn.GELU(),
                )
            )
        self.network = nn.Sequential(
            *layers,
            nn.AdaptiveAvgPool2d(3),
            nn.Flatten(),
            nn.Linear(96 * 9, 128),
            nn.GELU(),
            nn.Linear(128, 2),
        )
        self.register_buffer("center", torch.tensor([0.0, 0.45]))
        self.register_buffer("scale", torch.tensor([0.65, 0.35]))

    def forward(self, rgb):
        rgb = F.interpolate(
            rgb, size=(96, 96), mode="bilinear", align_corners=False, antialias=True
        )
        return self.center + self.scale * self.network(rgb).tanh()


def evaluate(predicted, target, selected):
    absolute = (predicted[selected] - target[selected]).abs()
    return {"photos": int(selected.sum()), "offset_mae": absolute.mean(dim=0).tolist()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--reference-offsets", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=45)
    args = parser.parse_args()
    if args.output.exists() or args.epochs < 1:
        parser.error("use a new output path and at least one epoch")
    manifest = args.dataset / "manifest.json"
    rows = json.loads(manifest.read_text())["assets"]
    train_rows = {r["digest"]: r for r in rows if r["split"] == "train"}
    labels = json.loads(args.reference_offsets.read_text())
    if (
        labels["split"] != "train"
        or not labels["reference_lights_on_disjoint_points"]
        or {r["digest"] for r in labels["rows"]} != train_rows.keys()
        or len(labels["rows"]) != len(train_rows)
    ):
        parser.error(
            "lights must be fitted on the original train photos and matching assets"
        )
    frames, offsets = [], []
    for row in labels["rows"]:
        photo_indices = row["prepared_view_indices"]
        if len(set(photo_indices)) != 8 or len(row["reference_light_offsets"]) != 8:
            parser.error("every asset must include all eight fixed photographs")
        with np.load(
            args.dataset / train_rows[row["digest"]]["file"], allow_pickle=False
        ) as cache:
            frames.extend(
                image_tensor(photo) for photo in cache["images"][photo_indices]
            )
        offsets.extend(
            x if x is not None else (float("nan"),) * 2
            for x in row["reference_light_offsets"]
        )
    images, target = torch.stack(frames), torch.tensor(offsets, dtype=torch.float32)
    valid = target.isfinite().all(dim=1)
    holdout = torch.arange(len(images)) % 8 >= 6
    train = valid & ~holdout
    if not train.any() or not (valid & holdout).any():
        parser.error("both train and held-out splits need fitted light labels")
    torch.manual_seed(42)
    rng = torch.Generator().manual_seed(39851)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.12)
    model = PhotoLighting().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0006)
    ids = torch.nonzero(train).flatten()
    for epoch in range(1, args.epochs + 1):
        steps = []
        for index in ids[torch.randperm(len(ids), generator=rng)].split(16):
            loss = F.smooth_l1_loss(
                model(images[index].to(device)), target[index].to(device), beta=0.10
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            steps.append(loss.detach())
        if epoch in (1, args.epochs) or epoch % 10 == 0:
            print(
                json.dumps({"epoch": epoch, "loss": float(torch.stack(steps).mean())}),
                flush=True,
            )
    with torch.inference_mode():
        predicted = torch.cat([model(x.to(device)).cpu() for x in images.split(32)])
    constant = target[train].mean(dim=0).expand_as(predicted)
    args.output.mkdir()
    save_checkpoint(
        args.output / "model.pt",
        {"model": model.state_dict(), "manifest_sha256": file_digest(manifest)},
    )
    for name, prediction in (("predicted", predicted), ("constant", constant)):
        results = [
            {
                "asset": r["asset"],
                "prepared_view_indices": r["prepared_view_indices"],
                "predicted_light_offsets": x.tolist(),
            }
            for r, x in zip(labels["rows"], prediction.reshape(-1, 8, 2), strict=True)
        ]
        write_json(args.output / f"{name}-offsets.json", {"rows": results})
    write_json(
        args.output / "metrics.json",
        {
            "train": evaluate(predicted, target, train),
            "holdout": evaluate(predicted, target, valid & holdout),
            "constant_holdout": evaluate(constant, target, valid & holdout),
            "parameters": sum(p.numel() for p in model.parameters()),
        },
    )


if __name__ == "__main__":
    main()
