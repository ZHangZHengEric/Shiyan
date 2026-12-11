"""Replay native history patches with overlapping reconstruction or an edge-only filter.

Use the original closed-loop references so changes measure display synthesis alone.
"""

import argparse
import json
from pathlib import Path
import cv2
import numpy as np
import torch
from patch_motion import COUNTS, PatchMotion, unpack_leaf
from sharp_packet import unpack_bits
from score_sharp_packet import DisplayCodec, rgba


def leaf_prediction(v, refs, border, h, w):
    size, ri, mode, x, y, _, _ = unpack_leaf(v)
    dx, dy = v[3:5]
    sx = np.clip(x + dx, 0, w - size)
    sy = np.clip(y + dy, 0, h - size)
    x0 = max(0, x - border)
    x1 = min(w, x + size + border)
    y0 = max(0, y - border)
    y1 = min(h, y + size + border)
    yy, xx = np.mgrid[y0 - y : y1 - y, x0 - x : x1 - x].astype("f")
    pred = cv2.remap(
        refs[ri].astype("f", copy=False),
        xx + np.float32(sx),
        yy + np.float32(sy),
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    if mode:
        pred += v[5:8]
        if COUNTS[mode]:
            spectrum = np.zeros((size, size), "f")
            for address, amplitude in v[8:].reshape(-1, 2):
                iy, ix = divmod(int(address), min(size, 16))
                spectrum[iy, ix] = amplitude
            dct = cv2.idct(spectrum)
            pred += cv2.remap(
                dct, xx, yy, cv2.INTER_NEAREST, borderMode=cv2.BORDER_REFLECT
            )[:, :, None]
    if border:
        wx = np.clip(
            np.minimum(xx + 0.5 + border, size - xx - 0.5 + border) / (2 * border), 0, 1
        )
        wy = np.clip(
            np.minimum(yy + 0.5 + border, size - yy - 0.5 + border) / (2 * border), 0, 1
        )
        weight = wx * wy
    else:
        weight = np.ones(xx.shape, "f")
    return pred.clip(0, 255), weight, (slice(y0, y1), slice(x0, x1))


def deblock(image, valid, axis, strength):
    a = image if axis == 1 else image.transpose(1, 0, 2)
    edge = valid if axis == 1 else valid.T
    # The nearest true edge on this layout is eight pixels away.
    for x in range(8, a.shape[1] - 2, 8):
        live = edge[:, x]
        p2, p1, p0, q0, q1, q2 = [a[:, x + i].copy() for i in (-3, -2, -1, 0, 1, 2)]
        internal = (
            np.abs(p2 - p1) + np.abs(q2 - q1) + np.abs(p1 - p0) + np.abs(q1 - q0)
        ).mean(1) / 4
        jump = q0 - p0
        select = (
            live
            & (np.abs(jump).mean(1) < 55)
            & (np.abs(jump).mean(1) > 1.25 * internal)
        )
        correction = (
            np.clip((3 * jump + p1 - q1) / 8, -strength, strength) * select[:, None]
        )
        a[:, x - 1] += correction
        a[:, x] -= correction
        a[:, x - 2] += 0.35 * correction
        a[:, x + 1] -= 0.35 * correction
    return image


def decode_block(wire, history):
    out = {k: [] for k in ("unchanged", "deblock", "lap2", "lap4")}
    values = unpack_bits(wire).reshape(4, 512)
    recent = []
    for v in values:
        refs = PatchMotion().refs(history, recent)
        refs = [a.astype("f") for a in refs]
        h, w = refs[0].shape[:2]
        src = refs[0].copy()
        pos = 1
        records = []
        vertical = np.zeros((h, w), bool)
        horizontal = vertical.copy()
        for _ in range(int(v[0])):
            size, _, mode, x, y, _, _ = unpack_leaf(v[pos:])
            n = 5 + (3 if mode else 0) + 2 * COUNTS[mode]
            rec = v[pos : pos + n]
            pos += n
            val, _, sl = leaf_prediction(rec, refs, 0, h, w)
            src[sl] = val
            vertical[y : y + size, x] = True
            if x + size < w:
                vertical[y : y + size, x + size] = True
            horizontal[y, x : x + size] = True
            if y + size < h:
                horizontal[y + size, x : x + size] = True
            records.append((size, rec))
        src = src.round().astype("uint8")
        recent.append(src)
        out["unchanged"].append(src)
        vimg = src.astype("f")
        deblock(vimg, vertical, 1, 10)
        deblock(vimg, horizontal, 0, 10)
        out["deblock"].append(vimg.round().clip(0, 255).astype("uint8"))
        for band in (2, 4):
            weighted = np.zeros((h, w, 3), "f")
            den = np.zeros((h, w), "f")
            for size, rec in records:
                pred, weight, sl = leaf_prediction(
                    rec, refs, min(band, size // 4), h, w
                )
                weighted[sl] += pred * weight[:, :, None]
                den[sl] += weight
            hold = np.maximum(1 - den, 0)
            res = (weighted + refs[0] * hold[:, :, None]) / (den + hold)[:, :, None]
            out[f"lap{band}"].append(res.round().clip(0, 255).astype("uint8"))
    return {k: np.stack(v) for k, v in out.items()}


def evaluate(cache, packets, index, refined, out):
    dc = DisplayCodec(cache / "decoder.pt", "cuda")
    c = torch.load(cache / f"clip-{index}.pt", weights_only=True, map_location="cpu")
    gt = c["target"].unflatten(0, (-1, 4)).cuda().float() / 255
    h, w = gt.shape[-2:]
    x, y, r, b = c["spec"]["relative_box"]
    sy = slice(round(y * h), round(b * h))
    sx = slice(round(x * w), round(r * w))
    wires = None if refined else (packets / "packets.bin").read_bytes()
    n = 0
    tot = {}
    frames = {}
    for j in range(1, len(gt)):
        history = rgba(dc.decode(c["truth"][j - 1 : j].cuda(), False))
        wire = (
            (packets / f"block-{j}.bin").read_bytes()
            if refined
            else wires[(j - 1) * 4096 : j * 4096]
        )
        mask = (gt[j].mean(1).diff(dim=0).abs() >= 5 / 255)[:, sy, sx]
        n += int(mask.sum())
        for key, arr in decode_block(wire, history).items():
            im = dc.project(arr)
            err = (im - gt[j]).square().mean(1)
            tot.setdefault(key, np.zeros(2))[:] += [
                err[1:, sy, sx][mask].double().sum().item(),
                err.double().mean().item(),
            ]
            frames.setdefault(key, []).append(rgba(im)[:, sy, sx])
    scores = {
        k: dict(
            moving_db=-10 * np.log10(v[0] / n),
            pixels=n,
            full_db=-10 * np.log10(v[1] / (len(gt) - 1)),
        )
        for k, v in tot.items()
    }
    (out / "scores.json").write_text(json.dumps(scores))
    np.savez_compressed(
        out / "frames.npz", **{k: np.concatenate(v) for k, v in frames.items()}
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cache", type=Path)
    p.add_argument("packets", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("index", type=int)
    p.add_argument("--refined", action="store_true")
    a = p.parse_args()
    a.out.mkdir()
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    with torch.inference_mode():
        evaluate(a.cache, a.packets, a.index, a.refined, a.out)
