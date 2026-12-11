"""Measure the same readout under its training crop size and whole-frame normalization."""

import argparse
import json
import math
from pathlib import Path
import numpy as np
import torch
from train_sharp_readout import Clip, Readout, frame
from score_sharp_packet import DisplayCodec, rgba


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("weights", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--side", type=int, nargs="+", default=[0, 128])
    p.add_argument("--width", type=int, default=48)
    a = p.parse_args()
    a.out.mkdir()
    torch.set_num_threads(2)
    net = Readout(a.width).cuda()
    net.load_state_dict(torch.load(a.weights, weights_only=True))
    net.eval()
    dc = DisplayCodec(a.root.resolve().parent / "cache/decoder.pt", "cuda")
    all_results = {}
    with torch.inference_mode():
        for i in range(3):
            c = Clip(a.root / f"train{i}")
            sy, sx = c.box()
            for side in a.side:
                vals = np.zeros(4)
                crops = []
                for j in range(c.n):
                    img = frame(net, c, j, side)
                    gt = c.target[j].float() / 255
                    mask = (gt.mean(1).diff(dim=0).abs() >= 5 / 255)[:, sy, sx]
                    raw = (img.clamp(0, 1) - gt).square().mean(1)[1:, sy, sx]
                    z = dc.codec.encode_blocks(img[None])[0][0]
                    pix = dc.decode(z)
                    err = (pix - gt).square().mean(1)
                    vals += (
                        raw[mask].double().sum().item(),
                        err[1:, sy, sx][mask].double().sum().item(),
                        mask.sum().item(),
                        err.mean().item(),
                    )
                    crops.append(rgba(pix)[:, sy, sx])
                scores = dict(
                    raw=-10 * math.log10(vals[0] / vals[2]),
                    hand_motion=-10 * math.log10(vals[1] / vals[2]),
                    full=-10 * math.log10(vals[3] / c.n),
                )
                all_results[f"{i}/{side}"] = scores
                print(i, side, scores, flush=True)
                np.savez_compressed(
                    a.out / f"clip{i}-tile{side}.npz", frames=np.concatenate(crops)
                )
    (a.out / "scores.json").write_text(json.dumps(all_results))


if __name__ == "__main__":
    main()
