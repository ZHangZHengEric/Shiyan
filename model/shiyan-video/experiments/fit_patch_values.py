"""Optimize only transmitted continuous motion, colors and DCT amplitudes on a fixed patch layout."""

import argparse
import json
import math
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F
from patch_motion import COUNTS, unpack_leaf
from sharp_packet import unpack_bits
from score_sharp_packet import DisplayCodec, rgba


def basis(side, address):
    a = np.zeros((side, side), dtype="f")
    i, j = divmod(int(address), min(16, side))
    a[i, j] = 1
    return cv2.idct(a)


class Layout:
    def __init__(self, wire, h, w):
        tok = unpack_bits(wire).reshape(4, 512)
        self.original = torch.from_numpy(tok).cuda()
        scales = np.zeros_like(tok)
        self.groups = []

        def gpu(x):
            return torch.as_tensor(np.asarray(x), device="cuda")

        for f, values in enumerate(tok):
            pos = 1
            parts = {}
            for _ in range(int(values[0])):
                side, ref, mode, x, y, _, _ = unpack_leaf(values[pos:])
                n = COUNTS[mode]
                scales[f, pos + 3 : pos + 5] = 1
                if mode:
                    scales[f, pos + 5 : pos + 8] = 8
                ids = []
                maps = []
                for k in range(n):
                    p = pos + 9 + 2 * k
                    scales[f, p] = side * 5
                    ids.append(p)
                    maps.append(basis(side, values[p - 1]))
                parts.setdefault((side, mode), []).append((x, y, ref, pos, ids, maps))
                pos += 5 + (3 if mode else 0) + 2 * n
            groups = []
            for (side, mode), rows in parts.items():
                x, y, refs, positions, ids, maps = zip(*rows)
                yy, xx = torch.meshgrid(
                    torch.arange(side, device="cuda"),
                    torch.arange(side, device="cuda"),
                    indexing="ij",
                )
                x = gpu(x)[:, None, None]
                y = gpu(y)[:, None, None]
                ref = gpu(refs)[:, None, None]
                dst = ((yy + y) * w + xx + x).flatten()
                groups.append(
                    (
                        side,
                        mode,
                        x,
                        y,
                        ref,
                        gpu(positions),
                        gpu(ids).long(),
                        gpu(maps).float(),
                        xx,
                        yy,
                        dst,
                    )
                )
            self.groups.append(groups)
        self.scales = gpu(scales)
        self.h = h
        self.w = w

    def decode(self, v, hist):
        results = []
        h, w = self.h, self.w
        for f, groups in enumerate(self.groups):
            last = results[-1] if results else hist[-1]
            refs = torch.cat((last, hist[-1], hist[-4]), 1)[None]
            indices = []
            patches = []
            for side, mode, x, y, ri, p, ids, basis, xx, yy, dst in groups:
                # Clamp the sample origin exactly as the integer predictor did.
                sx = (x + v[f, p + 3, None, None]).clamp(0, w - side) + xx
                sy = (y + v[f, p + 4, None, None]).clamp(0, h - side) + yy + ri * h
                grid = torch.stack(
                    ((sx + 0.5) * 2 / w - 1, (sy + 0.5) * 2 / (3 * h) - 1), -1
                )
                rgb = (
                    F.grid_sample(
                        refs,
                        grid.reshape(1, -1, side, 2),
                        align_corners=False,
                        padding_mode="border",
                    )
                    .reshape(3, -1, side, side)
                    .transpose(0, 1)
                )
                if mode:
                    rgb = (
                        rgb
                        + v[f, p[:, None] + torch.arange(5, 8, device="cuda")][
                            :, :, None, None
                        ]
                    )
                if COUNTS[mode]:
                    rgb = rgb + (basis * v[f, ids][:, :, None, None]).sum(1)[:, None]
                rgb = rgb.clamp(0, 255)
                rgb = rgb + (rgb.round() - rgb).detach()
                indices.append(dst)
                patches.append(rgb.transpose(0, 1).reshape(3, -1))
            result = (
                last.flatten(1)
                .index_copy(1, torch.cat(indices), torch.cat(patches, 1))
                .view_as(last)
                if indices
                else last
            )
            results.append(result)
        return torch.stack(results) / 255


def run(cache, index, source, out, steps):
    dc = DisplayCodec(cache / "decoder.pt", "cuda")
    dc.refine.requires_grad_(False)
    c = torch.load(cache / f"clip-{index}.pt", weights_only=True, map_location="cpu")
    truth = c["target"].unflatten(0, (-1, 4)).cuda().float() / 255
    h, w = truth.shape[-2:]
    x, y, r, b = c["spec"]["relative_box"]
    sl = (slice(round(y * h), round(b * h)), slice(round(x * w), round(r * w)))
    wire = (source / "packets.bin").read_bytes()
    sums = {}
    frames = {}
    n = 0
    elapsed = 0
    for j in range(1, len(truth)):
        gt = truth[j]
        mask = gt.mean(1).diff(dim=0).abs() >= 5 / 255
        m = mask[:, sl[0], sl[1]]
        n += int(m.sum())
        with torch.no_grad():
            hist = dc.decode(c["truth"][j - 1 : j].cuda(), False).mul(255).round()
        layout = Layout(wire[(j - 1) * 4096 : j * 4096], h, w)
        offsets = torch.zeros_like(layout.original, requires_grad=True)
        opt = torch.optim.Adam([offsets], lr=0.2)
        best = float("inf")
        best_wire = None
        start = time.perf_counter()
        for step in range(steps + 1):
            vals = (layout.original + layout.scales * offsets).bfloat16().float()
            im = layout.decode(vals, hist)
            error = (im - gt).square().mean(1)
            loss = error.mean() + 0.65 * error[1:][mask].sum() / mask.sum().clamp_min(1)
            val = loss.item()
            if val < best:
                best = val
                best_wire = (
                    vals.detach()
                    .bfloat16()
                    .view(torch.uint16)
                    .cpu()
                    .numpy()
                    .astype("<u2")
                    .tobytes()
                )
            if step == steps or not loss.requires_grad:
                break
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.param_groups[0]["lr"] = 0.2 * (
                0.1 + 0.45 * (1 + math.cos(step * math.pi / steps))
            )
            opt.step()
        elapsed += time.perf_counter() - start
        assert len(best_wire) == 4096
        (out / f"block-{j}.bin").write_bytes(best_wire)
        with torch.no_grad():
            # Parse afresh as a receiver. Positions and basis indices come only from the wire.
            for k, payload in [
                ("before", wire[(j - 1) * 4096 : j * 4096]),
                ("after", best_wire),
            ]:
                decoder = Layout(payload, h, w)
                raw = decoder.decode(decoder.original, hist)
                z = dc.codec.encode_blocks(raw[None])[0][0]
                res = dc.decode(z)
                err = (res - gt).square().mean(1)
                sums.setdefault(k, np.zeros(2))[:] += [
                    err[1:, sl[0], sl[1]][m].double().sum().item(),
                    err.double().mean().item(),
                ]
                frames.setdefault(k, []).append(rgba(res)[:, sl[0], sl[1]])
    scores = {
        k: dict(
            moving_db=-10 * np.log10(v[0] / n),
            pixels=n,
            full_db=-10 * np.log10(v[1] / (len(truth) - 1)),
        )
        for k, v in sums.items()
    }
    scores["encoder_fit_seconds_per_block"] = elapsed / (len(truth) - 1)
    (out / "scores.json").write_text(json.dumps(scores))
    np.savez_compressed(
        out / "frames.npz", **{k: np.concatenate(v) for k, v in frames.items()}
    )
    print(scores, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cache", type=Path)
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("index", type=int)
    p.add_argument("--steps", type=int, default=48)
    a = p.parse_args()
    a.out.mkdir()
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    run(a.cache, a.index, a.source, a.out, a.steps)
