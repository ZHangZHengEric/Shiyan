"""Measure the best occupancy threshold achievable without changing geometry logits."""

import argparse
import json
from pathlib import Path
from statistics import mean

import torch
from torch.utils.data import DataLoader

from calibrate_geometry import CalibrationViews
from shape_codec import (
    codec_from_checkpoint,
    encode_view_prefixes,
    image_encoder_from_checkpoint,
    sample_volume_logits,
)


def boundary_scores(logits, expected):
    count = expected.sum(dim=-1)
    positive = logits > 0
    intersection = (positive & expected).sum(dim=-1)
    union = (positive | expected).sum(dim=-1)
    zero = intersection / union.clamp_min(1)

    descending, indices = logits.sort(dim=-1, descending=True)
    matches = expected.gather(-1, indices).cumsum(dim=-1)
    ranks = torch.arange(1, logits.shape[-1] + 1, device=logits.device)
    overlaps = matches / (ranks + count[:, None] - matches).clamp_min(1)
    ties = descending[:, :-1] == descending[:, 1:]
    overlaps[:, :-1].masked_fill_(ties, -1)
    oracle, index = overlaps.max(dim=-1)
    cutoff = descending.gather(-1, index[:, None]).squeeze(-1)
    return torch.stack((zero, oracle, cutoff), dim=-1)


@torch.inference_mode()
def score_split(codec, encoder, norm, framed, loader, device):
    center, scale = norm
    rows = []
    for rgb, points, truth in loader:
        rgb, points, truth = (value.to(device) for value in (rgb, points, truth))
        codes = encode_view_prefixes(encoder, rgb, tuple(range(1, 9)), framed)
        scores = []
        for views in range(1, 9):
            code = codes[views] * scale + center
            logits = sample_volume_logits(codec.decode(code), points)
            scores.append(boundary_scores(logits, truth))
        rows.extend(torch.stack(scores, dim=1).cpu().tolist())
        if len(rows) % 100 == 0 or len(rows) == len(loader.dataset):
            print(
                json.dumps({"evaluated": len(rows), "total": len(loader.dataset)}),
                flush=True,
            )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.22)
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    codec = codec_from_checkpoint(state).to(device).eval()
    encoder = image_encoder_from_checkpoint(state).to(device).eval()
    codec.load_state_dict(state["codec"])
    encoder.load_state_dict(state["encoder"])
    norm = tuple(
        x.to(device)
        for x in (state.get("normalization") or (torch.zeros(1), torch.ones(1)))
    )
    summary = {}
    assets = {}
    for split in ("train", "val"):
        dataset = CalibrationViews(
            args.dataset, split, train_render_seed=38624, probe_seed=28104
        )
        loader = DataLoader(dataset, batch_size=4, num_workers=args.workers)
        rows = score_split(
            codec, encoder, norm, state.get("object_frame", False), loader, device
        )
        gates = (0.7, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9)
        summary[split] = {
            "assets": len(rows),
            "zero_joint": sum(
                all(score[0] >= gate for score, gate in zip(row, gates, strict=True))
                for row in rows
            ),
            "oracle_joint": sum(
                all(score[1] >= gate for score, gate in zip(row, gates, strict=True))
                for row in rows
            ),
            "by_view_count": [
                {
                    "views": index + 1,
                    "zero_mean_iou": mean(row[index][0] for row in rows),
                    "oracle_mean_iou": mean(row[index][1] for row in rows),
                    "zero_meeting": sum(row[index][0] >= gate for row in rows),
                    "oracle_meeting": sum(row[index][1] >= gate for row in rows),
                }
                for index, gate in enumerate(gates)
            ],
        }
        assets[split] = [
            {"digest": entry["digest"], "scores": scores}
            for (_, entry), scores in zip(dataset.rows, rows, strict=True)
        ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as output:
        json.dump(
            {
                "checkpoint": str(args.checkpoint),
                "columns": ["zero_iou", "oracle_iou", "oracle_last_included_logit"],
                "summary": summary,
                "assets": assets,
            },
            output,
            indent=2,
        )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
