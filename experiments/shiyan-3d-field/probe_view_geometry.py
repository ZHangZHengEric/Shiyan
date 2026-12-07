"""Compare one image's direct shape prediction and the fused field at identical probes."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from shiyan.three_d.checkpoint import load_checkpoint
from shiyan.three_d.data import image_tensor
from shiyan.three_d.model import ModelConfig, Shiyan3D, text_tokens


def quality(scores, truth):
    positive = scores > 0
    overlap = np.count_nonzero(positive & truth)
    union = np.count_nonzero(positive | truth)
    ordered = truth[np.argsort(-scores, kind="stable")]
    precision = np.cumsum(ordered) / np.arange(1, len(ordered) + 1)
    return {
        "iou": overlap / max(1, union),
        "average_precision": float(precision[ordered].mean())
        if ordered.any()
        else None,
    }


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--anchors", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.cuda.set_per_process_memory_fraction(0.20)
    manifest = json.loads((args.dataset / "manifest.json").read_text())
    sources = {
        row["digest"]: Path(row["path"])
        for row in json.loads((args.dataset / "preparation.json").read_text())[
            "sources"
        ]
    }
    selected = np.random.default_rng(955).choice(manifest["views"], 4, replace=False)
    with np.load(args.anchors, allow_pickle=False) as packed:
        points = torch.from_numpy(packed["points"])[None].cuda()
        targets = dict(zip(packed["digests"].tolist(), packed["occupied"]))
    checkpoint = load_checkpoint(args.checkpoint)
    config = ModelConfig(**checkpoint["config"])
    model = Shiyan3D(config)
    model.load_state_dict(checkpoint["model"])
    epoch = checkpoint["epoch"]
    del checkpoint
    model.cuda().eval()
    use_image = torch.ones(1, len(selected), dtype=torch.bool, device="cuda")
    tokens = text_tokens("", config.text_bytes)[None].cuda()
    use_text = torch.zeros(1, dtype=torch.bool, device="cuda")

    rows = []
    for row in manifest["assets"]:
        with np.load(args.dataset / row["file"], allow_pickle=False) as cache:
            images = torch.stack(
                [image_tensor(img) for img in cache["images"][selected]]
            )[None].cuda()
        planes, per_view = model.encode(
            images, use_image, tokens, use_text, return_view_shape=True
        )
        truth = targets[row["digest"]]
        logits = per_view[0].cpu().numpy()
        rows.append(
            {
                "asset": sources[row["digest"]].stem,
                "split": row["split"],
                "occupied_fraction": float(truth.mean()),
                "view_shape_logits_mean": quality(logits.mean(axis=0), truth),
                "fused": quality(-model.sdf(planes, points)[0].cpu().numpy(), truth),
            }
        )
    payload = json.dumps({"epoch": epoch, "assets": rows}, indent=2)
    args.output.write_text(payload + "\n")
    print(payload)


if __name__ == "__main__":
    main()
