"""Decode the closest codec grid in a trained projection's span, using true targets only for diagnosis."""

import argparse
import json
import math
from pathlib import Path
import numpy as np
import torch

from score_full_train_projection import load_head
from scale_local_projection import Corpus, build_evaluation
from score_sharp_packet import DisplayCodec, rgba


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "data", "weights", "out"):
        p.add_argument(key, type=Path)
    a = p.parse_args()
    a.out.mkdir()
    c = Corpus(a.data)
    items, _ = build_evaluation(a.root, c)
    head = load_head(a.weights)
    # QR operates on the effective output matrix in unscaled codec coordinates.
    w = head.weights.float() * head.channel_scale[None, None, :]
    q = torch.linalg.qr(w.transpose(1, 2), mode="reduced").Q
    dc = DisplayCodec(a.root.parent / "cache/decoder.pt", "cuda")
    pos = torch.arange(2304, device="cuda")
    results = {}
    for i, (spec, ids, z, codes, gt, _) in enumerate(items):
        x, y, r, b = spec["relative_box"]
        sx = slice(round(x * 1024), round(r * 1024))
        sy = slice(round(y * 576), round(b * 576))
        total = {k: 0.0 for k in ("model", "oracle", "codec", "swapped")}
        n = 0
        swap = torch.cat((codes[:, :8], codes.roll(-8, 0)[:, 8:]), 1)
        clips = {key: [] for key in total}
        for j in range(len(ids)):
            history = z[j].reshape(2304, 1024)
            base = history[:, None, -256:]
            delta = z[j + 1].reshape(2304, 4, 256) - base
            oracle = (base + torch.bmm(torch.bmm(delta, q), q.transpose(1, 2))).reshape(
                1, 36, 64, 1024
            )
            with torch.autocast("cuda", torch.bfloat16):
                pred = head(history, pos, head.condition(codes[j : j + 1])).reshape_as(
                    oracle
                )
                wrong = head(history, pos, head.condition(swap[j : j + 1])).reshape_as(
                    oracle
                )
            t = gt[j].cuda().float() / 255
            m = (t.mean(1).diff(dim=0).abs() >= 5 / 255)[:, sy, sx]
            n += int(m.sum())
            for key, g in (
                ("model", pred),
                ("oracle", oracle),
                ("codec", z[j + 1 : j + 2]),
                ("swapped", wrong),
            ):
                im = dc.decode(g)
                total[key] += (
                    (im - t).square().mean(1)[1:, sy, sx][m].double().sum().item()
                )
                clips[key].append(rgba(im)[:, sy, sx])
        results[str(i)] = {
            "pixels": n,
            "sse": total,
            "db": {k: -10 * math.log10(v / n) for k, v in total.items()},
        }
        np.savez_compressed(
            a.out / f"clip-{i}.npz", **{k: np.concatenate(v) for k, v in clips.items()}
        )
    (a.out / "scores.json").write_text(json.dumps(results))
    den = sum(row["pixels"] for row in results.values())
    print(
        {
            k: -10 * math.log10(sum(row["sse"][k] for row in results.values()) / den)
            for k in total
        },
        flush=True,
    )


if __name__ == "__main__":
    main()
