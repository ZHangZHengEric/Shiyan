"""Fit a global occupancy threshold for each view count using train assets."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from occupancy_fusion import decode_single_views, occupancy_fusion_from_checkpoint
from shape_codec import (
    codec_from_checkpoint,
    encode_view_prefixes,
    image_encoder_from_checkpoint,
    sample_volume_logits,
)
from shiyan.three_d.assets import CONTAINMENT_METHOD, Asset
from shiyan.three_d.data import file_digest, image_tensor, render_views


TRAIN_PROBE_SEED = 73408


class CalibrationViews(Dataset):
    def __init__(self, root, split, train_render_seed=None, *, probe_seed=None):
        self.root = root
        self.split = split
        self.train_render_seed = train_render_seed
        self.probe_seed = (
            (TRAIN_PROBE_SEED if split == "train" else 28104)
            if probe_seed is None
            else probe_seed
        )
        self.manifest = json.loads((root / "manifest.json").read_text())
        self.rows = [
            (index, row)
            for index, row in enumerate(self.manifest["assets"])
            if row["split"] == split
        ]
        self.sources = {
            row["digest"]: Path(row["path"])
            for row in json.loads((root / "preparation.json").read_text())["sources"]
        }

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        position, row = self.rows[index]
        digest = row["digest"]
        asset = Asset(self.sources[digest])
        if self.split == "train" and self.train_render_seed is None:
            with np.load(self.root / row["file"], allow_pickle=False) as cache:
                selected = np.random.default_rng([561, position]).choice(
                    len(cache["images"]), 8, replace=False
                )
                images = cache["images"][selected]
        else:
            seed = self.train_render_seed if self.split == "train" else 38624
            images, *_ = render_views(
                asset,
                np.random.default_rng([seed, int(digest[:8], 16)]),
                self.manifest["image_size"],
                8,
                self.manifest.get("render_min_size", self.manifest["image_size"]),
                self.manifest.get("vary_camera", False),
                self.manifest.get("vary_aspect", False),
            )
            images = images[np.random.default_rng(114).permutation(8)]
        points = np.random.default_rng(self.probe_seed + position).uniform(
            -1, 1, (16384, 3)
        )
        points = points.astype(np.float32)
        truth = asset.contains(points)
        return (
            torch.stack([image_tensor(image) for image in images]),
            torch.from_numpy(points),
            torch.from_numpy(truth),
        )


@torch.inference_mode()
def measure(model, loader, candidates, device, fusion=None):
    codec, image_model, center, scale, object_frame = model
    rows = []
    for images, points, truth in loader:
        images, points, truth = (value.to(device) for value in (images, points, truth))
        codes = encode_view_prefixes(
            image_model, images, tuple(range(1, 9)), object_frame
        )
        if fusion is not None:
            present = torch.ones(images.shape[:2], dtype=torch.bool, device=device)
            singles = decode_single_views(
                image_model, codec, images, present, center, scale, object_frame
            )
        batch = []
        truth = truth[:, None]
        for views in range(1, 9):
            latent = codes[views] * scale + center
            volume = codec.decode(latent)
            if fusion is not None and views > 1:
                volume = fusion(volume, singles[:, :views], present[:, :views])
            logits = sample_volume_logits(volume, points)
            predicted = logits[:, None] > candidates[None, :, None]
            intersection = (predicted & truth).sum(dim=-1)
            union = (predicted | truth).sum(dim=-1)
            batch.append(intersection / union.clamp(min=1))
        rows.append(torch.stack(batch, dim=1).cpu().numpy())
    return np.concatenate(rows)


def summarize(scores):
    thresholds = np.array([0.7] + [0.9] * 7)
    return {
        "mean_iou": scores.mean(axis=0).tolist(),
        "passing_by_view_count": (scores >= thresholds).sum(axis=0).tolist(),
        "passing_all_view_counts": int((scores >= thresholds).all(axis=1).sum()),
    }


def select_thresholds(training, joint=False):
    threshold = np.array([0.7] + [0.9] * 7)[None, :, None]
    near_gate = 1 / (1 + np.exp(-(training - threshold) / 0.05))
    best = (training + 0.25 * near_gate).mean(axis=0).argmax(axis=-1)
    if not joint:
        return best

    def score(indices):
        selected = training[:, np.arange(8), indices]
        margin = (selected - threshold[0, :, 0]).min(axis=1)
        smooth_joint = (1 / (1 + np.exp(-margin / 0.05))).mean()
        return (margin >= 0).mean() + 0.35 * smooth_joint + 0.2 * selected.mean()

    shared = (np.full(8, index) for index in range(training.shape[-1]))
    best = max((best, *shared), key=score)

    for _ in range(4):
        old = best.copy()
        for view in range(8):
            candidate = best.copy()
            winning_index = best[view]
            winning_score = score(best)
            for index in range(training.shape[-1]):
                candidate[view] = index
                value = score(candidate)
                if value > winning_score:
                    winning_index, winning_score = index, value
            best[view] = winning_index
        if np.array_equal(best, old):
            break
    return best


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--geometry-codec", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--train-render-seed", type=int)
    parser.add_argument("--joint", action="store_true")
    args = parser.parse_args()
    if args.train_render_seed is not None and (
        args.train_render_seed < 0 or args.train_render_seed == 38624
    ):
        parser.error(
            "train render seed must be nonnegative and independent of evaluation"
        )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.25)
    source = torch.load(args.geometry_codec, map_location="cpu", weights_only=True)
    codec = codec_from_checkpoint(source).to(device).eval()
    codec.load_state_dict(source["codec"])
    fusion = occupancy_fusion_from_checkpoint(source)
    if fusion is not None:
        fusion.to(device).eval()
    image = image_encoder_from_checkpoint(source).to(device).eval()
    image.load_state_dict(source["encoder"])
    center, scale = source.get("normalization") or (torch.zeros(1), torch.ones(1))
    model = (
        codec,
        image,
        center.to(device),
        scale.to(device),
        source.get("object_frame", False),
    )
    candidates = torch.arange(-12, 21, device=device, dtype=torch.float32) / 4
    loaders = {
        split: DataLoader(
            CalibrationViews(args.dataset, split, args.train_render_seed),
            batch_size=4,
            num_workers=args.workers,
        )
        for split in ("train", "val")
    }
    training = measure(model, loaders["train"], candidates, device, fusion)
    best = select_thresholds(training, args.joint)
    zero = int(torch.where(candidates == 0)[0].item())
    validation = measure(model, loaders["val"], candidates, device, fusion)
    report = {
        "geometry_sha256": file_digest(args.geometry_codec),
        "view_logit_thresholds": candidates[best.tolist()].tolist(),
        "fit_split": "train",
        "reference_containment": CONTAINMENT_METHOD,
        "train_render_seed": args.train_render_seed,
        "train_probe_seed": TRAIN_PROBE_SEED,
        "joint_objective": args.joint,
        "train_assets": len(training),
        "dev_assets": len(validation),
    }
    for split, values in (("train", training), ("dev", validation)):
        report[split] = {
            "zero_threshold": summarize(values[:, :, zero]),
            "calibrated": summarize(values[:, np.arange(8), best]),
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
