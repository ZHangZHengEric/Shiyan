"""Compare equal-width adaptive coordinate codes and their uncompressed sampling controls."""

import argparse
import json
from pathlib import Path
import numpy as np
import torch
import cv2
from adaptive_coordinates import encode, receive, oracle
from train_region_codec import prep_eval
from score_sharp_packet import DisplayCodec, rgba
from region_codec import RegionCodec


def measure(net, dc, cache, index, mode, output, split):
    spec, samples = prep_eval(cache, index, dc)
    totals = np.zeros(4)
    panels = {k: [] for k in ("compressed", "oracle")}
    for hist, gt, *_ in samples:
        wire = encode(net, hist, gt, mode)
        truth = torch.from_numpy(gt).cuda().permute(0, 3, 1, 2).float() / 255
        h, w = gt.shape[1:3]
        x, y, r, b = spec["relative_box"]
        sy = slice(round(y * h), round(b * h))
        sx = slice(round(x * w), round(r * w))
        mask = (truth.mean(1).diff(dim=0).abs() >= 5 / 255)[:, sy, sx]
        totals[2] += mask.sum().item()
        for j, (key, raw) in enumerate(
            [
                ("compressed", receive(net, hist, wire)),
                ("oracle", oracle(hist, gt, mode)),
            ]
        ):
            pix = dc.decode(dc.codec.encode_blocks(raw.float()[None])[0][0])
            err = (pix - truth).square().mean(1)
            totals[j] += err[1:, sy, sx][mask].double().sum().item()
            if not j:
                totals[3] += err.double().mean().item()
            panels[key].append(rgba(pix)[:, sy, sx])
    np.savez_compressed(
        output / f"{split}-{index}-{mode}.npz",
        **{k: np.concatenate(v) for k, v in panels.items()},
    )
    return {
        "moving_db": -10 * np.log10(totals[0] / totals[2]),
        "oracle_db": -10 * np.log10(totals[1] / totals[2]),
        "pixels": int(totals[2]),
        "full_db": -10 * np.log10(totals[3] / len(samples)),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("root", "weights", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("mode", choices=["mass", "wide", "uniform"])
    a = p.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    a.out.mkdir()
    net = RegionCodec().cuda().eval()
    net.load_state_dict(torch.load(a.weights, weights_only=True))
    dc = DisplayCodec(a.root.parent / "cache/decoder.pt", "cuda")
    scores = {}
    with torch.inference_mode():
        for split, cache, indices in [
            ("train", a.root.parent / "cache", range(3)),
            ("dev", a.root / "eval-cache", range(3, 7)),
        ]:
            for i in indices:
                key = f"{split}-{i}"
                scores[key] = measure(net, dc, cache, i, a.mode, a.out, split)
                (a.out / "scores.json").write_text(json.dumps(scores))
                print(key, scores[key], flush=True)
