"""Fit a real, fixed-size packet against seen RGB, replaying the frozen regional and native heads."""

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from region_codec import RegionCodec
from scene_regions import crop_frames
from score_full_train_projection import load_head
from score_sharp_packet import DisplayCodec, rgba
from train_region_codec import transmit


class Receiver:
    def __init__(self, region, head, dc, history, pixels, header):
        self.region, self.head, self.dc = region, head, dc
        self.box = tuple((header[:4] * 8).int().tolist())
        self.history = history.reshape(2304, 1024)
        self.prev = (
            torch.from_numpy(crop_frames(pixels, self.box))
            .cuda()
            .permute(0, 3, 1, 2)
            .reshape(1, 12, 240, 272)
            .float()
            / 255
        )
        self.bias = dc.codec.basis.sum((1, 2, 3))
        self.pos = torch.arange(2304, device="cuda").reshape(36, 64)

    def regional_grid(self, values):
        x, y, r, b = self.box
        with torch.autocast("cuda", torch.bfloat16):
            pred = self.region.decode(
                self.prev, values[8:].reshape(1, 8, 15, 17).bfloat16()
            ).reshape(4, 3, 240, 272)
        residual = F.interpolate(
            pred.float() - self.prev[:, -3:],
            size=(b - y, r - x),
            mode="bicubic",
            align_corners=False,
        )
        side = F.pad(
            residual - values[4:8, None, None, None],
            (x % 16, (-r) % 16, y % 16, (-b) % 16),
        )
        delta = F.conv2d(side, self.dc.codec.basis, stride=16).bfloat16().float()
        delta = F.pad(
            delta, (x // 16, 64 - (r + 15) // 16, y // 16, 36 - (b + 15) // 16)
        )
        delta = delta + values[4:8, None, None, None] * self.bias[None, :, None, None]
        return delta.permute(2, 3, 0, 1).reshape(36, 64, 1024)

    def grid(self, values, bounds):
        delta = self.regional_grid(values)
        sx, sy, ex, ey = bounds
        pos = self.pos[sy:ey, sx:ex].reshape(-1)
        local = delta[sy:ey, sx:ex].reshape(-1, 1024)
        with torch.autocast("cuda", torch.bfloat16):
            out = self.head(
                torch.cat((self.history[pos], local), -1),
                pos,
                self.head.condition(values[None]),
            )
        return out.reshape(1, ey - sy, ex - sx, 1024)


def moments(image, target, hand, motion):
    x, y, r, b = hand
    error = (image - target).square().mean(1)
    select = motion[:, y:b, x:r]
    return dict(
        hand_sse=error[1:, y:b, x:r][select].double().sum().item(),
        hand_pixels=select.sum().item(),
        motion_sse=error[1:][motion].double().sum().item(),
        motion_pixels=motion.sum().item(),
        full_sse=error.double().sum().item(),
        full_pixels=error.numel(),
    )


def packet_from_bytes(payload):
    if len(payload) != 4096:
        raise ValueError("expected exactly 2048 BF16 values")
    return (
        torch.from_numpy(np.frombuffer(payload, "<u2").copy())
        .view(torch.bfloat16)
        .cuda()
        .float()
    )


def measure(args):
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    cache = args.root.parent / "cache"
    dc = DisplayCodec(cache / "decoder.pt", "cuda")
    dc.refine.requires_grad_(False)
    en = RegionCodec().cuda().eval().requires_grad_(False)
    en.load_state_dict(
        torch.load(args.root / "full-region-epoch/weights.pt", weights_only=True)
    )
    head = load_head(args.weights).requires_grad_(False)
    sample = torch.load(
        cache / f"clip-{args.clip}.pt", map_location="cpu", weights_only=True, mmap=True
    )
    grids = sample["truth"].cuda().bfloat16().float()
    target = sample["target"].reshape(-1, 4, 3, 576, 1024)
    hand = tuple(
        round(v * s)
        for v, s in zip(sample["spec"]["relative_box"], (1024, 576, 1024, 576))
    )
    x, y, r, b = hand
    all_cells = (0, 0, 64, 36)
    dest = args.out / args.objective
    dest.mkdir(parents=True, exist_ok=True)
    names = ("initial", "refit", "codec", "original")
    clips = {name: [] for name in names}
    records = []
    payloads = []
    for j in range(1, min(len(grids), args.blocks + 1)):
        with torch.no_grad():
            pixels = rgba(dc.decode(grids[j - 1 : j], False))
            gt = target[j].cuda().float() / 255
            motion = gt.mean(1).diff(dim=0).abs() >= 5 / 255
            header_and_code = packet_from_bytes(
                transmit(en, pixels, target[j].permute(0, 2, 3, 1).numpy())
            )
            receiver = Receiver(en, head, dc, grids[j - 1], pixels, header_and_code)
            first = dc.decode(receiver.grid(header_and_code, all_cells))
            ref = dc.decode(grids[j : j + 1])
        if args.objective == "hand":
            # Four codec cells provide convolution context for the frozen display refiner.
            bounds = (
                max(0, x // 16 - 4),
                max(0, y // 16 - 4),
                min(64, (r + 15) // 16 + 4),
                min(36, (b + 15) // 16 + 4),
            )
            sx = slice(x - 16 * bounds[0], r - 16 * bounds[0])
            sy = slice(y - 16 * bounds[1], b - 16 * bounds[1])
            truth = gt[:, :, y:b, x:r]
            mask = motion[:, y:b, x:r]
        else:
            bounds = all_cells
            sx = sy = slice(None)
            truth, mask = gt, motion
        delta = torch.zeros_like(header_and_code[8:], requires_grad=True)
        scale = head.code_scale[8:].float().clamp_min(0.01)
        opt = torch.optim.Adam([delta], lr=args.lr)
        best = float("inf")
        base_error = (first - gt).square().mean(1)
        base_full = base_error.mean().clamp_min(1e-12)
        base_motion = base_error[1:][motion].mean().clamp_min(1e-12)
        price = 1.0
        for step in range(args.steps + 1):
            opt.zero_grad(set_to_none=True)
            token = (
                torch.cat((header_and_code[:8], header_and_code[8:] + delta * scale))
                .bfloat16()
                .float()
            )
            image = dc.decode(receiver.grid(token, bounds))[:, :, sy, sx]
            err = (image - truth).square().mean(1)
            moving_mse = err[1:][mask].mean()
            full_mse = err.mean()
            if args.objective == "constrained":
                ratio = full_mse / base_full
                loss = moving_mse / base_motion + price * ratio
                value = moving_mse.detach().item()
                eligible = step == 0 or ratio.detach().item() <= 1
                price = max(
                    0.05, min(40.0, price + 0.40 * (ratio.detach().item() - 0.995))
                )
            else:
                loss = moving_mse + 0.2 * full_mse
                value = loss.detach().item()
                eligible = True
            if not math.isfinite(loss.detach().item()):
                raise FloatingPointError(f"nonfinite packet objective for block {j}")
            if eligible and value < best:
                best = value
                best_step = step
                best_packet = token.detach().bfloat16().clone()
            if step == args.steps:
                break
            loss.backward()
            if step == 0 and (
                delta.grad is None
                or not delta.grad.isfinite().all()
                or delta.grad.abs().sum() == 0
            ):
                raise RuntimeError("invalid gradient to the BF16 packet")
            opt.param_groups[0]["lr"] = (
                args.lr
                * min(1, (step + 1) / 8)
                * (0.12 + 0.44 * (1 + math.cos(math.pi * step / args.steps)))
            )
            opt.step()
        with torch.no_grad():
            payload = (
                best_packet.view(torch.uint16).cpu().numpy().astype("<u2").tobytes()
            )
            payloads.append(payload)
            replay = dc.decode(receiver.grid(packet_from_bytes(payload), all_cells))
            if (
                args.objective == "constrained"
                and (replay - gt).square().mean() > base_full * 1.00002
            ):
                raise ValueError(
                    "replayed packet violated the per-block full-image MSE constraint"
                )
            record = {"block": j, "best_step": best_step}
            for name, image in zip(names, (first, replay, ref, gt)):
                clips[name].append(rgba(image)[:, y:b, x:r])
                if name != "original":
                    record[name] = moments(image, gt, hand, motion)
            records.append(record)
        print(
            j,
            best_step,
            round(
                -10
                * math.log10(
                    record["refit"]["hand_sse"] / record["refit"]["hand_pixels"]
                ),
                3,
            ),
            flush=True,
        )
    (dest / f"clip-{args.clip}.json").write_text(
        json.dumps(
            dict(
                source=sample["spec"],
                objective=args.objective,
                steps=args.steps,
                records=records,
            )
        )
    )
    (dest / f"clip-{args.clip}.bf16").write_bytes(b"".join(payloads))
    np.savez_compressed(
        dest / f"clip-{args.clip}.npz",
        **{k: np.concatenate(v) for k, v in clips.items()},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "weights", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("--clip", type=int, required=True)
    p.add_argument("--steps", type=int, default=160)
    p.add_argument("--blocks", type=int, default=17)
    p.add_argument("--lr", type=float, default=0.12)
    p.add_argument(
        "--objective", choices=("hand", "scene", "constrained"), default="scene"
    )
    measure(p.parse_args())
