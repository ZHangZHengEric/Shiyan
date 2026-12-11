"""A history-only extrapolated base frame plus rate-controlled local corrections."""

import argparse
import json
from pathlib import Path
import cv2
import numpy as np
import torch
from patch_motion import PatchMotion, offers, select
from sharp_packet import pack_bits, quant, unpack_bits
from score_sharp_packet import DisplayCodec, rgba


class VelocityPrior(PatchMotion):
    def __init__(self):
        self.estimator = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)

    def predicted(self, history, recent):
        tail = list(history[-2:]) + recent[-2:]
        prev, last = tail[-2:]
        h, w = last.shape[:2]
        prev_gray = cv2.cvtColor(prev, cv2.COLOR_RGB2GRAY)
        last_gray = cv2.cvtColor(last, cv2.COLOR_RGB2GRAY)
        flow = self.estimator.calc(last_gray, prev_gray, None)
        yy, xx = np.mgrid[:h, :w].astype("f")
        query_x = xx + flow[:, :, 0]
        query_y = yy + flow[:, :, 1]
        before = cv2.remap(
            prev_gray,
            query_x,
            query_y,
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        trust = np.exp(-cv2.blur(np.abs(before.astype("f") - last_gray), (5, 5)) / 20)
        flow *= trust[:, :, None]
        # Approximate the inverse forward map in the previous frame's coordinates.
        at = cv2.remap(
            flow,
            xx + flow[:, :, 0],
            yy + flow[:, :, 1],
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        warped = cv2.remap(
            last,
            xx + at[:, :, 0],
            yy + at[:, :, 1],
            cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_REPLICATE,
        )
        return [warped, last, history[-4]]

    def encode(self, gt, history, sequential=True):
        recent = []
        parts = []
        for target in gt:
            best = float("inf")
            old = recent[-1] if recent else history[-1]
            weight = 1 + 2 * (np.abs(target.astype("f") - old).mean(2) > 5)
            for flag, refs in enumerate(
                (self.refs(history, recent), self.predicted(history, recent))
            ):
                records = select(offers(target, refs), 510)
                values = np.concatenate(([len(records)], *records)).astype("f")
                token = np.r_[np.pad(values, (0, 511 - len(values))), float(flag)]
                wire = pack_bits(quant(token))
                recon = self.decode_frame(unpack_bits(wire)[:511], refs)
                loss = (((recon.astype("f") - target) ** 2).mean(2) * weight).sum()
                if loss < best:
                    best = loss
                    chosen = (wire, recon)
            parts.append(chosen[0])
            recent.append(chosen[1])
        return b"".join(parts)

    def decode(self, wire, history, sequential=True):
        if len(wire) != 4096:
            raise ValueError("incorrect token width")
        recent = []
        for v in unpack_bits(wire).reshape(4, 512):
            refs = (
                self.predicted(history, recent) if v[-1] else self.refs(history, recent)
            )
            recent.append(self.decode_frame(v[:-1], refs))
        return np.stack(recent)


def run(cache, index, out):
    dc = DisplayCodec(cache / "decoder.pt", "cuda")
    c = torch.load(cache / f"clip-{index}.pt", weights_only=True, map_location="cpu")
    gt = c["target"].unflatten(0, (-1, 4)).cuda().float() / 255
    h, w = gt.shape[-2:]
    x, y, r, b = c["spec"]["relative_box"]
    sy = slice(round(y * h), round(b * h))
    sx = slice(round(x * w), round(r * w))
    alg = VelocityPrior()
    reader = VelocityPrior()
    sse = full = 0.0
    n = flags = 0
    panels = []
    for j in range(1, len(gt)):
        hist = rgba(dc.decode(c["truth"][j - 1 : j].cuda(), False))
        block = c["target"][4 * j : 4 * j + 4].permute(0, 2, 3, 1).numpy()
        wire = alg.encode(block, hist)
        (out / f"{j:03d}.bin").write_bytes(wire)
        flags += int(unpack_bits(wire).reshape(4, 512)[:, -1].sum())
        im = dc.project(reader.decode(wire, hist))
        e = (im - gt[j]).square().mean(1)
        mask = (gt[j].mean(1).diff(dim=0).abs() >= 5 / 255)[:, sy, sx]
        sse += e[1:, sy, sx][mask].double().sum().item()
        n += int(mask.sum())
        full += e.double().mean().item()
        panels.append(rgba(im)[:, sy, sx])
    scores = dict(
        moving_db=-10 * np.log10(sse / n),
        pixels=n,
        full_db=-10 * np.log10(full / (len(gt) - 1)),
        extrapolated=flags,
        frames=4 * (len(gt) - 1),
    )
    (out / "scores.json").write_text(json.dumps(scores))
    np.savez_compressed(out / "frames.npz", frames=np.concatenate(panels))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cache", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("index", type=int)
    a = p.parse_args()
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    a.out.mkdir()
    with torch.inference_mode():
        run(a.cache, a.index, a.out)
