"""Test explicit motion compensation and a learned residual with the same 2048-value budget."""

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np
import torch

from aligned_region import decode_code, estimate, receive, residual_code, warp
from region_codec import RegionCodec, SHAPE
from scene_regions import crop_frames, region_box
from score_sharp_packet import DisplayCodec
from train_region_codec import brightness_outside, eval_pack, prep_eval, to_net


def transmit(net, history, gt):
    box = region_box(history[-1], gt)
    pair = crop_frames(np.concatenate((history, gt)), box)
    x = to_net(pair[None])
    flow = torch.from_numpy(estimate(pair[:4], pair[4:])).cuda()[None].bfloat16()
    prev = warp(x[:, 9:12], flow)
    with torch.autocast("cuda", torch.bfloat16):
        code = residual_code(net, prev, x[:, 12:])
    meta = np.r_[np.asarray(box) / 8, brightness_outside(history, gt, box)]
    token = torch.cat(
        (code.new_tensor(meta), flow.flatten(), code.flatten())
    ).bfloat16()
    if token.numel() != 2048:
        raise ValueError("incorrect token size")
    return token.view(torch.uint16).cpu().numpy().astype("<u2").tobytes()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "weights", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--steps", type=int, default=2048)
    args = parser.parse_args()
    args.out.mkdir()
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    torch.manual_seed(125)
    rng = np.random.default_rng(2084)
    net = RegionCodec(aligned=True).cuda().to(memory_format=torch.channels_last)
    net.load_state_dict(torch.load(args.weights, weights_only=True))
    images, flows = [], []
    for directory in sorted((args.root / "region-data").glob("training-*")):
        knots = np.load(directory / "flow.npy")
        for path in sorted(directory.glob("*.png")):
            images.append(cv2.imread(str(path), cv2.IMREAD_COLOR).reshape(8, *SHAPE, 3))
            flows.append(knots[int(path.stem)])
    opt = torch.optim.AdamW(net.parameters(), lr=1.5e-4, fused=True)
    for step in range(1, args.steps + 1):
        batch = rng.integers(len(images), size=8)
        x = to_net(np.stack([images[i] for i in batch]))
        flow = torch.from_numpy(np.stack([flows[i] for i in batch])).cuda().bfloat16()
        if rng.random() < 0.5:
            x = x.flip((-1,))
            flow = flow.flip((-1,))
            flow[:, :, 0].neg_()
        prev = warp(x[:, 9:12], flow)
        cur = x[:, 12:]
        with torch.autocast("cuda", torch.bfloat16):
            pred = decode_code(net, prev, residual_code(net, prev, cur))
        truth = cur.unflatten(1, (4, 3))
        error = (pred.float().reshape_as(truth) - truth).square().mean(2)
        active = truth.mean(2).diff(dim=1).abs() >= 5 / 255
        loss = error.mean() + 0.65 * (
            error[:, 1:] * active
        ).sum() / active.sum().clamp_min(1)
        opt.param_groups[0]["lr"] = (
            1.5e-4
            * min(1, step / 45)
            * (0.15 + 0.425 * (1 + math.cos(math.pi * step / args.steps)))
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1)
        opt.step()
    torch.save(net.state_dict(), args.out / "weights.pt")
    dc = DisplayCodec(args.root.parent / "cache/decoder.pt", "cuda")
    with torch.inference_mode():
        net.eval()
        result = {}
        for cache, indices, split in [
            (args.root.parent / "cache", range(3), "train-segments"),
            (args.root / "eval-cache", range(3, 7), "dev"),
        ]:
            for i in indices:
                key = f"{split}-{i}"
                result[key] = eval_pack(
                    net,
                    prep_eval(cache, i, dc),
                    dc,
                    args.out / f"{key}.npz",
                    transmit,
                    receive,
                )
                print(key, result[key], flush=True)
                (args.out / "scores.json").write_text(json.dumps(result))


if __name__ == "__main__":
    main()
