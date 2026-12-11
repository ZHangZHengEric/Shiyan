"""Budget: 8 header values, 256 displacement samples, 1784 learned BF16 residual samples."""

import cv2
import numpy as np
import torch
from torch.nn import functional as F
from scene_regions import crop_frames
from region_codec import SHAPE


def estimate(prev, cur):
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    source = cv2.cvtColor(prev[-1], cv2.COLOR_RGB2GRAY)
    knots = []
    for idx in (1, 3):
        target = cv2.cvtColor(cur[idx], cv2.COLOR_RGB2GRAY)
        f = dis.calc(target, source, None)
        a = np.clip(np.abs(source.astype("f") - target) + 3, 3, 100)
        z = (
            cv2.resize(f * a[:, :, None], (8, 8), interpolation=cv2.INTER_AREA)
            / cv2.resize(a, (8, 8), interpolation=cv2.INTER_AREA)[:, :, None]
        )
        knots.append(z.transpose(2, 0, 1))
    return np.stack(knots)


def expand(knots):
    # [B,2,2,8,8]; units are canonical pixels. BF16 is the actual transmitted precision.
    a, b = knots.float().unbind(1)
    return torch.stack((a * 0.5, a, (a + b) * 0.5, b), dim=1)


def warp(prev, knots, box=None):
    batch = prev.shape[0]
    h, w = prev.shape[-2:]
    x, y, r, b = box if box is not None else (0, 0, w, h)
    yy, xx = torch.meshgrid(
        torch.arange(y, b, device=prev.device) + 0.5,
        torch.arange(x, r, device=prev.device) + 0.5,
        indexing="ij",
    )
    shift = F.interpolate(
        expand(knots).flatten(0, 1),
        size=(b - y, r - x),
        mode="bilinear",
        align_corners=False,
    ).permute(0, 2, 3, 1)
    scales = shift.new_tensor([(r - x) / SHAPE[1], (b - y) / SHAPE[0]])
    base = torch.stack((xx, yy), dim=-1)
    field = (base + shift * scales) * shift.new_tensor([2 / w, 2 / h]) - 1
    source = prev[:, None].expand(-1, 4, -1, -1, -1).flatten(0, 1)
    return (
        F.grid_sample(
            source.float(),
            field,
            mode="bicubic",
            padding_mode="border",
            align_corners=False,
        )
        .clamp(0, 1)
        .reshape(batch, 12, b - y, r - x)
    )


def residual_code(net, prev, cur):
    z = net.encoder(prev, cur).flatten(1)[:, :1784].bfloat16()
    return z


def decode_code(net, prev, v):
    z = F.pad(v.float(), (0, 2040 - 1784)).reshape(-1, 8, 15, 17)
    return net.decode(prev, z)


def receive(net, history, packet):
    v = (
        torch.from_numpy(np.frombuffer(packet, "<u2").copy())
        .cuda()
        .view(torch.bfloat16)
        .float()
    )
    if v.numel() != 2048:
        raise ValueError("invalid aligned region packet")
    x, y, r, b = (v[:4] * 8).round().int().tolist()
    prev = (
        torch.from_numpy(crop_frames(history, (x, y, r, b))[-1])
        .cuda()
        .permute(2, 0, 1)[None]
        .float()
        / 255
    )
    knots = v[8:264].reshape(1, 2, 2, 8, 8)
    p = warp(prev, knots)
    with torch.autocast("cuda", torch.bfloat16):
        patch = decode_code(net, p, v[264:][None]).reshape(4, 3, *SHAPE)
    native = torch.from_numpy(history[-1]).cuda().permute(2, 0, 1)[None].float() / 255
    out = (native + v[4:8, None, None, None]).expand(4, -1, -1, -1).clone()
    wr = warp(native, knots, (x, y, r, b)).reshape(4, 3, b - y, r - x)
    delta = F.interpolate(
        patch - p.reshape(4, 3, *SHAPE),
        size=(b - y, r - x),
        mode="bicubic",
        align_corners=False,
    )
    out[:, :, y:b, x:r] = wr + delta
    return out
