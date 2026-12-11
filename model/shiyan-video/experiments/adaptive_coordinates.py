"""Encode two 1-D coordinate maps and a continuous residual into one 2048-value block."""

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from region_codec import SHAPE
from scene_regions import region_box
from train_region_codec import to_net, brightness_outside

INTERVALS = 8
HEADER = 4 + 2 * (INTERVALS - 1) + 4
FEATURES = 2048 - HEADER


def coordinates(history, target, mode):
    h, w = target.shape[1:3]

    def thumb(f):
        return cv2.resize(
            f, (max(1, w // 4), max(1, h // 4)), interpolation=cv2.INTER_AREA
        )

    prev = thumb(history[-1])
    cur = np.stack([thumb(f) for f in target])
    x, y, r, b = region_box(prev, cur)
    x, y, r, b = (4 * x, 4 * y, min(4 * r, w), min(4 * b, h))
    if mode == "wide":
        x, y, r, b = 0, 0, w, h
    difference = np.max(np.abs(cur.astype(np.float32) - prev).mean(-1), axis=0)
    activity = (
        np.maximum(difference[y // 4 : (b + 3) // 4, x // 4 : (r + 3) // 4] - 3, 0)
        ** 1.5
    )

    def knots(mass):
        uniform = np.linspace(0, 1, INTERVALS + 1)
        if mode == "uniform" or not mass.any():
            return uniform[1:-1]
        mass = mass + max(1e-6, mass.mean() * 0.08)
        cdf = np.r_[0, np.cumsum(mass, dtype=np.float64)]
        return np.interp(uniform[1:-1] * cdf[-1], cdf, np.linspace(0, 1, len(cdf)))

    return np.concatenate(
        (np.array((x, y, r, b)) / 8, knots(activity.sum(0)), knots(activity.sum(1)))
    )


def bfloat_round(a):
    return torch.from_numpy(np.asarray(a, np.float32)).bfloat16().float().numpy()


def grid(meta, h, w):
    x, y, r, b = np.rint(meta[:4] * 8).astype(int)
    if not (0 <= x < r <= w and 0 <= y < b <= h):
        raise ValueError("invalid region")

    def axis(v, start, end, n):
        unit = np.r_[0, v, 1]
        # Quantization can collapse adjacent knots. Ensure an invertible map in both processes.
        unit = 0.997 * unit + 0.003 * np.linspace(0, 1, len(unit))
        native = start + unit * (end - start)
        canon = np.linspace(0, n, len(native))
        forward = np.interp(np.arange(n) + 0.5, canon, native) - 0.5
        reverse = np.interp(np.arange(start, end) + 0.5, native, canon) - 0.5
        return forward.astype("f"), reverse.astype("f")

    fx, rx = axis(meta[4:11], x, r, SHAPE[1])
    fy, ry = axis(meta[11:18], y, b, SHAPE[0])
    return (x, y, r, b), np.meshgrid(fx, fy), np.meshgrid(rx, ry)


def resample(frames, coords):
    return np.stack(
        [
            cv2.remap(
                f,
                *coords,
                interpolation=cv2.INTER_CUBIC,
                borderMode=cv2.BORDER_REPLICATE,
            )
            for f in frames
        ]
    )


def train_view(pair, mode):
    meta = bfloat_round(coordinates(pair[:4], pair[4:], mode))
    _, forward, _ = grid(meta, *pair.shape[1:3])
    return resample(pair, forward)


def encode(net, hist, gt, mode):
    meta = bfloat_round(coordinates(hist, gt, mode))
    box, forward, _ = grid(meta, *hist.shape[1:3])
    x = to_net(resample(np.concatenate((hist, gt)), forward)[None])
    with torch.autocast("cuda", torch.bfloat16):
        z = net.encoder(x[:, :12], x[:, 12:]).flatten()[:FEATURES]
    header = np.r_[meta, brightness_outside(hist, gt, box)]
    stream = (
        torch.cat((z.new_tensor(header), z))
        .bfloat16()
        .view(torch.uint16)
        .cpu()
        .numpy()
        .astype("<u2")
        .tobytes()
    )
    if len(stream) != 4096:
        raise ValueError("incorrect wire length")
    return stream


def receive(net, hist, wire):
    if len(wire) != 4096:
        raise ValueError("incorrect wire length")
    v = torch.from_numpy(np.frombuffer(wire, "<u2").copy()).view(torch.bfloat16).float()
    box, forward, reverse = grid(v[:18].numpy(), *hist.shape[1:3])
    prev = resample(hist, forward)
    ref = (
        torch.from_numpy(prev).cuda().permute(0, 3, 1, 2).reshape(1, 12, *SHAPE).float()
        / 255
    )
    z = F.pad(v[HEADER:].cuda(), (0, 2040 - FEATURES)).reshape(1, 8, 15, 17)
    with torch.autocast("cuda", torch.bfloat16):
        patch = net.decode(ref, z).reshape(4, 3, *SHAPE)
    delta = (patch - ref[:, -3:]).permute(0, 2, 3, 1).float().cpu().numpy()
    return restore(hist, box, reverse, delta, v[18:22].numpy())


def restore(hist, box, reverse, delta, brightness):
    x, y, r, b = box
    last = hist[-1].astype(np.float32) / 255
    full = last[None] + brightness.astype(np.float32)[:, None, None, None]
    full[:, y:b, x:r] = last[None, y:b, x:r] + resample(delta, reverse)
    return torch.from_numpy(full).cuda().permute(0, 3, 1, 2)


def oracle(hist, gt, mode):
    meta = bfloat_round(coordinates(hist, gt, mode))
    box, forward, reverse = grid(meta, *hist.shape[1:3])
    delta = gt.astype(np.float32) / 255 - hist[-1].astype(np.float32) / 255
    return restore(
        hist, box, reverse, resample(delta, forward), brightness_outside(hist, gt, box)
    )
