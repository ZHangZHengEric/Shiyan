"""Encoder-side refinement of 2040 BF16 measurements; no target is available at the receiver."""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from train_region_codec import prep_eval, to_net, brightness_outside, receive
from region_codec import RegionCodec, SHAPE
from scene_regions import crop_frames
from score_sharp_packet import DisplayCodec, rgba


def receiver(net, history, packet, mode):
    if mode == "skip":
        return receive(net, history, packet)
    values = (
        torch.from_numpy(np.frombuffer(packet, "<u2").copy())
        .cuda()
        .view(torch.bfloat16)
        .float()
    )
    x, y, r, b = (values[:4] * 8).round().int().tolist()
    prev = (
        torch.from_numpy(crop_frames(history, (x, y, r, b)))
        .cuda()
        .permute(0, 3, 1, 2)
        .reshape(1, 12, *SHAPE)
        .float()
        / 255
    )
    with torch.autocast("cuda", torch.bfloat16):
        patch = (
            net.decode(prev, values[8:].reshape(1, 8, 15, 17))
            .reshape(4, 3, *SHAPE)
            .float()
        )
    return from_patch(patch, prev, history, (x, y, r, b), values[4:8], mode)


def from_patch(patch, prev, history, box, bright, mode):
    x, y, r, b = box
    last = torch.from_numpy(history[-1]).cuda().permute(2, 0, 1)[None].float() / 255

    def up(v):
        return F.interpolate(
            v, size=(b - y, r - x), mode="bicubic", align_corners=False
        )

    value = up(patch)
    if mode == "skip":
        value = value + last[:, :, y:b, x:r] - up(prev[:, -3:])
    elif mode == "gated":
        change = (patch - prev[:, -3:]).abs().mean(1, keepdim=True)
        gate = up(torch.exp(-18 * F.avg_pool2d(change, 5, 1, 2))).clamp(0, 1)
        value = value + gate * (last[:, :, y:b, x:r] - up(prev[:, -3:]))
    out = (last + bright[:, None, None, None]).expand(4, -1, -1, -1).clone()
    out[:, :, y:b, x:r] = value
    return out


def run(net, dc, cache, index, path, steps, mode):
    with torch.no_grad():
        spec, samples = prep_eval(cache, index, dc)
    crops = []
    sums = np.zeros(8)
    duration = 0.0
    for j, (history, gt, box, pair) in enumerate(samples):
        x, y, r, b = box
        data = to_net(pair[None])
        prev, cur = data[:, :12], data[:, 12:]
        truth = torch.from_numpy(gt.copy()).cuda().permute(0, 3, 1, 2).float() / 255
        active = truth.mean(1).diff(dim=0).abs() >= 5 / 255
        lum = torch.as_tensor(
            brightness_outside(history, gt, box), device="cuda"
        ).float()
        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
            initial = net.encoder(prev, cur).float()
        code = initial.detach().clone().requires_grad_()
        opt = torch.optim.Adam([code], lr=0.015)
        best_value = float("inf")
        best_code = None
        begin = time.perf_counter()
        for step in range(steps + 1):
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", torch.bfloat16):
                patch = net.decode(prev, code.bfloat16().float()).reshape(4, 3, *SHAPE)
            pred = from_patch(patch.float(), prev, history, box, lum, mode)
            err = (pred[:, :, y:b, x:r] - truth[:, :, y:b, x:r]).square().mean(1)
            motion = active[:, y:b, x:r]
            loss = err.mean() + 0.8 * (err[1:] * motion).sum() / motion.sum().clamp_min(
                1
            )
            val = loss.detach().item()
            if val < best_value:
                best_value = val
                best_code = code.detach().bfloat16().clone()
            if step == steps:
                break
            loss.backward()
            opt.param_groups[0]["lr"] = 0.02 * (
                0.1 + 0.9 * (1 + math.cos(step * math.pi / max(steps, 1))) / 2
            )
            opt.step()
        duration += time.perf_counter() - begin
        header = torch.cat((code.new_tensor(box) / 8, lum))
        wire = (
            torch.cat((header, best_code.flatten()))
            .bfloat16()
            .view(torch.uint16)
            .cpu()
            .numpy()
            .astype("<u2")
            .tobytes()
        )
        assert len(wire) == 4096
        (path / f"{index}-{j + 1}.bin").write_bytes(wire)
        with torch.no_grad():
            raw = receiver(net, history, wire, mode)
            z = dc.codec.encode_blocks(raw[None])[0][0]
            im = dc.decode(z)
            ceiling = from_patch(
                cur.reshape(4, 3, *SHAPE), prev, history, box, lum, mode
            )
            z2 = dc.codec.encode_blocks(ceiling[None])[0][0]
            ideal = dc.decode(z2)
            e = (im - truth).square().mean(1)
            ec = (ideal - truth).square().mean(1)
            h, w = gt.shape[1:3]
            left, top, right, bottom = spec["relative_box"]
            sy = slice(round(top * h), round(bottom * h))
            sx = slice(round(left * w), round(right * w))
            m = active[:, sy, sx]
            sums += (
                e[1:, sy, sx][m].double().sum().item(),
                m.sum().item(),
                e.mean().item(),
                e[1:][active].double().sum().item(),
                active.sum().item(),
                ec[1:, sy, sx][m].double().sum().item(),
                ec[1:][active].double().sum().item(),
                (r - x) * (b - y) / (h * w),
            )
            crops.append(rgba(im)[:, sy, sx])
    a, n, full, s, m, o, of, area = sums

    def db(v):
        return -10 * math.log10(max(v, 1e-15))

    result = dict(
        hand_motion=db(a / n),
        full=db(full / len(samples)),
        scene_motion=db(s / m),
        exact_patch_hand=db(o / n),
        exact_patch_scene_motion=db(of / m),
        mean_area=area / len(samples),
        encoder_update_seconds=duration / len(samples),
        roi_pixels=int(n),
        squared_error=a,
        source=spec,
    )
    np.savez_compressed(path / f"clip{index}.npz", frames=np.concatenate(crops))
    (path / f"clip{index}.json").write_text(json.dumps(result))
    print(index, result["hand_motion"], result["exact_patch_hand"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cache", type=Path)
    p.add_argument("weights", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--steps", type=int, default=48)
    p.add_argument("--mode", choices=["skip", "replace", "gated"], default="gated")
    p.add_argument("--clips", type=int, nargs="+", required=True)
    a = p.parse_args()
    a.out.mkdir(exist_ok=False)
    torch.set_num_threads(1)
    model = RegionCodec().cuda().eval().requires_grad_(False)
    model.load_state_dict(torch.load(a.weights, weights_only=True))
    dc = DisplayCodec(a.cache / "decoder.pt", "cuda")
    for i in a.clips:
        run(model, dc, a.cache, i, a.out, a.steps, a.mode)
