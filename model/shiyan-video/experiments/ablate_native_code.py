"""On the same trained head, replace only the 2040 learned features with a different block's features."""

import argparse
import json
from pathlib import Path

import cv2
import torch

from native_grid_head import NativeHead, evaluate, samples
from region_codec import RegionCodec
from score_sharp_packet import DisplayCodec


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "weights", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--warp", action="store_true")
    a = parser.parse_args()
    a.out.mkdir()
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    dc = DisplayCodec(a.root.parent / "cache/decoder.pt", "cuda")
    encoder = RegionCodec().cuda().eval()
    encoder.load_state_dict(
        torch.load(a.root / "full-region-epoch/weights.pt", weights_only=True)
    )
    model = NativeHead(a.warp).cuda().eval()
    model.load_state_dict(torch.load(a.weights, weights_only=True))
    with torch.inference_mode():
        clips = samples(a.root.parent / "cache", range(3), dc, encoder)
        shifted = []
        for spec, rows in clips:
            altered = []
            for j, (prev, gt, code, prob) in enumerate(rows):
                other = rows[(j + 8) % len(rows)][2]
                altered.append((prev, gt, torch.cat((code[:8], other[8:])), prob))
            shifted.append((spec, altered))
        result = evaluate(model, dc, shifted, a.out)
        (a.out / "scores.json").write_text(json.dumps(result))


if __name__ == "__main__":
    main()
