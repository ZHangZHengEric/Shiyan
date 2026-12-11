"""Choose history patches and native-resolution DCT innovations under a fixed scalar budget.

This is an encoder-assisted reconstruction control. Locations and coefficient addresses are
charged to the same BF16 token as displacements and amplitudes. No target is used by receive.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from sharp_packet import quant, pack_bits, unpack_bits
from score_sharp_packet import DisplayCodec, eval_clip

SIZES = (8, 16, 32, 64)
COUNTS = (0, 0, 3, 8, 18)


def patch(ref, x, y, side, dx, dy):
    h, w = ref.shape[:2]
    xx = int(np.clip(x + dx, 0, w - side))
    yy = int(np.clip(y + dy, 0, h - side))
    return ref[yy : yy + side, xx : xx + side].astype("f")


def unpack_leaf(value):
    code, x, y, dx, dy = value[:5].astype(int)
    size = SIZES[code % 4]
    ref = code // 4 % 3
    mode = code // 12
    return size, ref, mode, x * 8, y * 8, dx, dy


def render(record, refs):
    size, ref, mode, x, y, dx, dy = unpack_leaf(record)
    rgb = patch(refs[ref], x, y, size, dx, dy)
    if mode:
        rgb += record[5:8]
        if COUNTS[mode]:
            spec = np.zeros((size, size), np.float32)
            extent = min(size, 16)
            for addr, amplitude in record[8:].reshape(-1, 2):
                iy, ix = divmod(int(addr), extent)
                spec[iy, ix] = amplitude
            rgb += cv2.idct(spec)[:, :, None]
    return np.uint8(np.rint(rgb).clip(0, 255))


def displacements(gray, target, x, y, side):
    h, w = gray.shape
    radius = 24 if side <= 16 else 36
    x0, y0 = max(0, x - radius), max(0, y - radius)
    window = gray[y0 : min(h, y + side + radius), x0 : min(w, x + side + radius)]
    scores = cv2.matchTemplate(window, target, cv2.TM_SQDIFF)
    _, _, (ix, iy), _ = cv2.minMaxLoc(scores)
    return ix + x0 - x, iy + y0 - y


def offers(target, refs):
    h, w = target.shape[:2]
    if h % 64 or w % 64:
        raise ValueError("the diagnostic expects dimensions divisible by 64")
    gray = [cv2.cvtColor(a, cv2.COLOR_RGB2GRAY) for a in refs]
    tgt = cv2.cvtColor(target, cv2.COLOR_RGB2GRAY)
    change = np.abs(target.astype("f") - refs[0]).mean(-1)
    weight = 1 + 2 * (change > 5)
    baseline = ((target.astype("f") - refs[0]) ** 2).mean(-1) * weight
    result = {}
    for si, side in enumerate(SIZES):
        masses = baseline.reshape(h // side, side, w // side, side).sum((1, 3))
        # Permit a wider frontier than could possibly fit in 512 values.
        limit = min(masses.size, 180 if side == 8 else 140)
        for k in np.argpartition(masses.ravel(), -limit)[-limit:]:
            iy, ix = divmod(int(k), w // side)
            x, y = ix * side, iy * side
            initial = float(masses[iy, ix])
            if initial < side * side * 4:
                continue
            sl = (slice(y, y + side), slice(x, x + side))
            gt = target[sl].astype("f")
            wt = weight[sl]
            best = float("inf")
            for ri, src in enumerate(refs):
                dx, dy = displacements(gray[ri], tgt[sl], x, y, side)
                pred = patch(src, x, y, side, dx, dy)
                diff = gt - pred
                loss = (np.mean(diff * diff, axis=2) * wt).sum()
                if loss < best:
                    best = loss
                    chosen = (ri, dx, dy, diff)
            ri, dx, dy, diff = chosen
            dc = diff.mean((0, 1))
            spectrum = cv2.dct((diff - dc).mean(2))
            extent = min(side, 16)
            co = spectrum[:extent, :extent].flatten()
            co[0] = 0
            order = np.argsort(-np.abs(co))[:18]
            records = []
            for mode, n in enumerate(COUNTS):
                values = [si + 4 * ri + 12 * mode, x // 8, y // 8, dx, dy]
                if mode:
                    values.extend(dc)
                if n:
                    values.extend(np.stack((order[:n], co[order[:n]]), axis=1).ravel())
                rec = quant(values)
                pred = render(rec, refs)
                gain = initial - (((gt - pred) ** 2).mean(-1) * wt).sum()
                if gain > 0:
                    records.append((len(rec), gain, rec))
            if records:
                result[side, x, y] = records
    return result


def select(options, budget):
    # For a given scalar price choose between coding a whole tile or its four children.
    keys = sorted(
        {
            (s, x // s * s, y // s * s)
            for side, x, y in options
            for s in SIZES
            if s >= side
        }
    )

    def choose(price):
        chosen = {}
        for side, x, y in keys:
            children = (
                [
                    chosen.get((side // 2, x + dx, y + dy), (0, []))
                    for dx in (0, side // 2)
                    for dy in (0, side // 2)
                ]
                if side > 8
                else []
            )
            val = sum(v for v, _ in children)
            records = [r for _, rr in children for r in rr]
            for cost, gain, rec in options.get((side, x, y), ()):
                if gain - price * cost > val:
                    val, records = gain - price * cost, [rec]
            chosen[side, x, y] = val, records
        return [r for (side, _, _), (_, rr) in chosen.items() if side == 64 for r in rr]

    if not options:
        return []
    lo = 0
    hi = max(g / c for opts in options.values() for c, g, _ in opts) + 1
    feasible = []
    for _ in range(16):
        price = (lo + hi) / 2
        rr = choose(price)
        if sum(map(len, rr)) <= budget:
            feasible = rr
            hi = price
        else:
            lo = price
    return feasible


class PatchMotion:
    def refs(self, hist, recent):
        return [
            recent[-1] if len(recent) else hist[-1],
            hist[-1],
            hist[max(0, len(hist) - 4)],
        ]

    def decode_frame(self, values, refs):
        n = int(values[0])
        pos = 1
        out = refs[0].copy()
        for _ in range(n):
            size, _, mode, x, y, _, _ = unpack_leaf(values[pos:])
            length = 5 + (3 if mode else 0) + 2 * COUNTS[mode]
            out[y : y + size, x : x + size] = render(values[pos : pos + length], refs)
            pos += length
        if pos > len(values):
            raise ValueError("packet overflow")
        return out

    def encode(self, gt, history, sequential=True):
        recent = []
        chunks = []
        for frame in gt:
            refs = self.refs(history, recent if sequential else [])
            rec = select(offers(frame, refs), 511)
            token = np.concatenate(([len(rec)], *rec)).astype("f")
            token = np.pad(token, (0, 512 - len(token)))
            chunks.append(pack_bits(quant(token)))
            recent.append(self.decode_frame(unpack_bits(chunks[-1]), refs))
        return b"".join(chunks)

    def decode(self, packet, history, sequential=True):
        if len(packet) != 4096:
            raise ValueError("expected 2048 BF16 values")
        recent = []
        for values in unpack_bits(packet).reshape(4, 512):
            recent.append(
                self.decode_frame(
                    values, self.refs(history, recent if sequential else [])
                )
            )
        return np.stack(recent)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cache", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("index", type=int)
    a = p.parse_args()
    a.out.mkdir()
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    c = torch.load(
        a.cache / f"clip-{a.index}.pt", weights_only=True, map_location="cpu"
    )
    with torch.inference_mode():
        eval_clip(
            c,
            DisplayCodec(a.cache / "decoder.pt", "cuda"),
            PatchMotion(),
            "sequential",
            a.out,
        )
    print(json.loads((a.out / "result.json").read_text()), flush=True)
