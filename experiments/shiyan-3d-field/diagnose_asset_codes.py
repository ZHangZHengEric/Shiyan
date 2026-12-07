"""Test the geometry decoder and training loss with known train-asset identity."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from shiyan.three_d.assets import Asset
from shiyan.three_d.data import TrainingDataset
from shiyan.three_d.model import ModelConfig, Shiyan3D
from shiyan.three_d.train import batch_losses, make_loader


class AssetExamples(TrainingDataset):
    def __getitem__(self, index):
        values = super().__getitem__(index)
        values["tokens"] = torch.tensor([index // self.samples_per_asset])
        return values


class AssetConditionedField(Shiyan3D):
    def __init__(self, config, assets):
        super().__init__(config)
        self.asset_codes = torch.nn.Embedding(assets, 4 * config.width)
        torch.nn.init.normal_(self.asset_codes.weight, std=0.1)

    def encode(self, images, image_present, tokens, text_present):
        # Feed four trainable condition tokens into the same geometry decoder.
        return self.planes_for_assets(tokens[:, 0])

    def planes_for_assets(self, asset_ids):
        features = self.asset_codes(asset_ids).view(
            len(asset_ids), 4, self.config.width
        )
        mask = torch.zeros(features.shape[:2], dtype=torch.bool, device=features.device)
        return self.decode_tokens(features, mask)


@torch.inference_mode()
def score(model, dataset):
    sources = {
        row["digest"]: Path(row["path"])
        for row in json.loads((dataset.path / "preparation.json").read_text())[
            "sources"
        ]
    }
    xyz = np.random.default_rng(1729).uniform(-1, 1, (65536, 3)).astype(np.float32)
    points = torch.as_tensor(xyz, device="cuda")[None]
    output = []
    for index, (row, _) in enumerate(dataset.records):
        source = sources[row["digest"]]
        expected = Asset(source).contains(xyz)
        planes = model.planes_for_assets(torch.tensor([index], device="cuda"))
        predicted = (model.sdf(planes, points)[0] < 0).cpu().numpy()
        union = (predicted | expected).sum()
        output.append(
            {
                "asset": source.stem,
                "iou": float((predicted & expected).sum() / union) if union else 0.0,
            }
        )
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=100)
    args = parser.parse_args()
    torch.manual_seed(42)
    torch.cuda.set_per_process_memory_fraction(0.15)
    config = ModelConfig(**json.loads(args.config.read_text()))
    dataset = AssetExamples(
        args.dataset, "train", config, 8, 6144, ("image",), 42, samples_per_asset=6
    )
    model = AssetConditionedField(config, len(dataset.records)).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
    trace = []
    for epoch in range(args.epochs):
        model.train()
        dataset.epoch = epoch
        total = 0.0
        for batch in make_loader(dataset, 1, 0, 42 + epoch, shuffle=True):
            optimizer.zero_grad(set_to_none=True)
            loss, _, _ = batch_losses(
                model,
                batch,
                torch.device("cuda"),
                regularize_geometry=True,
                surface_supervision=True,
            )
            loss.mean().backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total += loss.detach().item()
        if epoch in (12, 29, 59, args.epochs - 1):
            model.eval()
            row = {
                "epoch": epoch + 1,
                "loss": total / len(dataset),
                "assets": score(model, dataset),
            }
            trace.append(row)
            print(json.dumps(row), flush=True)
    args.output.write_text(json.dumps({"trace": trace}, indent=2) + "\n")


if __name__ == "__main__":
    main()
