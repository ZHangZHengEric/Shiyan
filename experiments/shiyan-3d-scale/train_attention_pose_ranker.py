"""Fit matching camera rankers with and without geometry-attention evidence."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from shiyan.three_d.data import write_json


class AttentionPoseRanker(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.register_buffer("offset", torch.zeros(channels))
        self.register_buffer("scale", torch.ones(channels))
        self.network = nn.Sequential(
            nn.Linear(channels, 32),
            nn.GELU(),
            nn.Linear(32, 16),
            nn.GELU(),
            nn.Linear(16, 1),
        )

    def forward(self, values):
        return self.network(
            ((values - self.offset) / self.scale).clamp(-10, 10)
        ).squeeze(-1)


def samples(folder):
    paths = sorted(folder.glob("*.npz"))
    features, reprojection, angles, assets = [], [], [], []
    for index, path in enumerate(paths):
        with np.load(path, allow_pickle=False) as sample:
            valid = np.isfinite(sample["reprojection"])
            keep = valid.any(axis=1)
            x, y, delta = (
                sample[key][keep] for key in ("features", "reprojection", "angles")
            )
            if (
                x.shape[1:] != (4, 12)
                or y.shape != delta.shape
                or not np.isfinite(x).all()
            ):
                raise ValueError(
                    f"candidate dimensions or feature values are invalid in {path}"
                )
            features.append(x)
            reprojection.append(y)
            angles.append(delta)
            assets.append(np.full(keep.sum(), index, dtype=np.int32))
    if not paths:
        raise ValueError(f"no candidate observations in {folder}")
    return len(paths), [
        torch.from_numpy(np.concatenate(items))
        for items in (features, reprojection, angles, assets)
    ]


def fit(features, errors, width, epochs):
    torch.manual_seed(7815)
    model = AttentionPoseRanker(width)
    inputs = features[..., :width]
    observed = inputs[errors.isfinite()]
    model.offset.copy_(observed.mean(0))
    model.scale.copy_(observed.std(0, correction=0).clamp_min(0.03))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    loader = DataLoader(TensorDataset(inputs, errors), batch_size=128, shuffle=True)
    for _ in range(epochs):
        for x, y in loader:
            target = (-y / 0.10).softmax(1)
            logits = model(x).masked_fill(~y.isfinite(), -100)
            loss = -(target * logits.log_softmax(1)).sum(1).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
    return model.eval()


@torch.inference_mode()
def evaluate(control, spatial, values):
    features, reprojection, angles, asset_indices = values
    valid = reprojection.isfinite()
    picks = torch.stack(
        (
            valid.to(torch.int8).argmax(1),
            control(features[..., :9]).masked_fill(~valid, -torch.inf).argmax(1),
            spatial(features).masked_fill(~valid, -torch.inf).argmax(1),
            reprojection.argmin(1),
        ),
        dim=-1,
    )
    variants = (
        "retained",
        "learned_without_attention",
        "learned_attention",
        "reference_oracle",
    )
    scores = torch.stack(
        (reprojection.gather(1, picks) * 0.5, angles.gather(1, picks)), dim=-1
    ).numpy()
    assets = np.unique(asset_indices.numpy())
    means = np.stack(
        [scores[asset_indices.numpy() == asset].mean(0) for asset in assets]
    )
    draws = np.random.default_rng(2645).integers(len(assets), size=(5000, len(assets)))
    pairs = means - means[:, 1:2]
    ci = np.quantile(pairs[draws].mean(1), (0.025, 0.975), axis=0)
    return {
        "assets_with_candidates": len(assets),
        "photos_with_candidates": len(scores),
        "metrics": {
            name: {
                "mean_projection_error_image_fraction": float(means[:, i, 0].mean()),
                "mean_angle_degrees": float(means[:, i, 1].mean()),
                "paired_ci95_vs_learned_without_attention": ci[:, i].T.tolist(),
            }
            for i, name in enumerate(variants)
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("train", "dev", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--epochs", type=int, default=20)
    args = parser.parse_args()
    if args.output.exists() or args.epochs < 1:
        parser.error("expected a new output directory and positive training epochs")
    train_spec, dev_spec = (
        json.loads((folder / "metadata.json").read_text())
        for folder in (args.train, args.dev)
    )
    if (
        train_spec.pop("split") != "train"
        or dev_spec.pop("split") != "val"
        or train_spec != dev_spec
    ):
        raise ValueError(
            "train and validation must use the same frozen projection stack"
        )
    train_assets, train = samples(args.train)
    dev_assets, dev = samples(args.dev)
    if dev_assets != 50 or len(train[0]) == 0 or len(dev[0]) == 0:
        raise ValueError(
            "training candidates and complete independent validation are required"
        )
    control = fit(*train[:2], 9, args.epochs)
    spatial = fit(*train[:2], 12, args.epochs)
    report = {
        "training_assets": train_assets,
        "training_photos": len(train[0]),
        "dev_assets": dev_assets,
        "source": train_spec,
        "validation": evaluate(control, spatial, dev),
    }
    args.output.mkdir(parents=True)
    for name, model in (("control", control), ("attention", spatial)):
        torch.save(
            {"model": model.state_dict(), "source": train_spec},
            args.output / f"{name}.pt",
        )
    write_json(args.output / "verified-validation.json", report)


if __name__ == "__main__":
    main()
