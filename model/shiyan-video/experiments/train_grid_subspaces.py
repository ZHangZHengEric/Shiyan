"""Measure the local linear output capacity on all training blocks using native codec residuals."""

import argparse
import json
import math
from pathlib import Path
import numpy as np
import torch
from scale_local_projection import Corpus, build_evaluation
from score_sharp_packet import DisplayCodec


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "data", "out"):
        p.add_argument(key, type=Path)
    a = p.parse_args()
    a.out.mkdir()
    c = Corpus(a.data)
    torch.set_num_threads(1)
    cov = torch.zeros(2304, 256, 256, device="cuda", dtype=torch.float32)
    torch.set_float32_matmul_precision("high")
    count = 0
    for i, row in enumerate(c.rows):
        for j in range(1, row["blocks"], 96):
            n = min(96, row["blocks"] - j)
            start = row["offset"] + j
            bits = np.array(c.grids[start - 1 : start + n], copy=True)
            g = (
                torch.from_numpy(bits)
                .view(torch.bfloat16)
                .cuda()
                .float()
                .reshape(n + 1, 2304, 4, 256)
            )
            delta = (
                (g[1:] - g[:-1, :, -1:])
                .transpose(0, 1)
                .reshape(2304, n * 4, 256)
                .contiguous()
            )
            cov.baddbmm_(delta.transpose(1, 2), delta)
            count += n * 4
        if i % 10 == 9:
            print("recordings", i + 1, flush=True)
    cov /= count
    dirs = []
    variance = []
    for group in cov.split(32):
        val, vec = torch.linalg.eigh((group + group.transpose(1, 2)) * 0.5)
        dirs.append(vec.flip(-1).transpose(1, 2).contiguous().cpu())
        variance.append(val.flip(-1).clamp_min(0).cpu())
    v = torch.cat(dirs)
    s = torch.cat(variance)
    torch.save(
        dict(
            directions=v[:, :96].half().contiguous(),
            variance=s[:, :96].contiguous(),
            source_frames=count,
        ),
        a.out / "init.pt",
    )
    del cov, dirs
    dc = DisplayCodec(a.root.parent / "cache/decoder.pt", "cuda")
    items, _ = build_evaluation(a.root, c)
    rows = {}
    for rank in (32, 96, 192, 256):
        # Full rank is the identity control for the complete projection and decoder path.
        vt = v[:, :rank].cuda()
        sq = 0.0
        n = 0
        clips = []
        for spec, ids, z, code, gt, _ in items:
            x, y, r, b = spec["relative_box"]
            sx = slice(round(x * 1024), round(r * 1024))
            sy = slice(round(y * 576), round(b * 576))
            local_sq = 0.0
            local_n = 0
            for j in range(len(ids)):
                hist = z[j].reshape(2304, 4, 256)[:, -1:]
                delta = z[j + 1].reshape(2304, 4, 256) - hist
                proj = torch.bmm(torch.bmm(delta, vt.transpose(1, 2)), vt) + hist
                im = dc.decode(proj.reshape(1, 36, 64, 1024))
                t = gt[j].cuda().float() / 255
                m = (t.mean(1).diff(dim=0).abs() >= 5 / 255)[:, sy, sx]
                local_sq += (
                    (im - t).square().mean(1)[1:, sy, sx][m].double().sum().item()
                )
                local_n += int(m.sum())
            sq += local_sq
            n += local_n
            clips.append(-10 * math.log10(local_sq / local_n))
        rows[rank] = dict(
            db=-10 * math.log10(sq / n),
            clips=clips,
            pixels=n,
            energy_fraction=float(s[:, :rank].sum() / s.sum()),
        )
    (a.out / "scores.json").write_text(json.dumps(rows))
    print(rows, flush=True)


if __name__ == "__main__":
    main()
