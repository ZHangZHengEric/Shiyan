"""Give a spatial readout repeated supervision on exactly one seen four-frame hand crop."""

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np
import torch

from native_detail_synthesis import NativeDetailHead
from score_sharp_packet import DisplayCodec, rgba
from train_native_texture import gpu, prepare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "manifest", "base", "checkpoint", "output"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--steps", type=int, default=2048)
    parser.add_argument("--normalize-output", action="store_true")
    parser.add_argument("--trained-only", action="store_true")
    parser.add_argument(
        "--inspect",
        action="store_true",
        help="measure gradients without updating any weights",
    )
    args = parser.parse_args()
    args.output.mkdir(exist_ok=False)
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    dc = DisplayCodec(args.root.parent / "cache/decoder.pt", "cuda")
    dc.refine.requires_grad_(False)
    data, ids, specs = prepare(args.root, args.manifest, args.base, dc, False)
    item = data[ids[0][9]]
    left, top, right, bottom = specs[0]["relative_box"]
    x = round((left + right) * 32) - 6
    y = round((top + bottom) * 18) - 6
    gy, gx = slice(y, y + 12), slice(x, x + 12)
    py, px = slice(16 * y, 16 * (y + 12)), slice(16 * x, 16 * (x + 12))
    z = gpu(item["z"][gy, gx])[None].float()
    h = gpu(item["hist"][gy, gx])[None].float()
    target = gpu(item["original"][:, py, px]).permute(0, 3, 1, 2).float() / 255
    target = target[:, :, 48:-48, 48:-48]
    motion = target.mean(1).diff(dim=0).abs() >= 5 / 255
    packet = gpu(item["packet"])[None].float()
    scene = gpu(item["scene"])[None].float()
    origin = z.new_tensor([[x, y]])
    noise = torch.randn(1, 32, generator=torch.Generator().manual_seed(257)).cuda()
    weights = torch.load(args.checkpoint, map_location="cpu", weights_only=True)[
        "model"
    ]
    region = (slice(None), slice(None), slice(48, -48), slice(48, -48))
    results = []
    import swanlab

    for name in ("trained",) if args.trained_only else ("trained", "fresh"):
        torch.manual_seed(3807)
        net = NativeDetailHead("spatial", args.normalize_output).cuda()
        if name == "trained":
            net.load_state_dict(weights)
        else:
            for key in ("packet_mean", "packet_std"):
                getattr(net, key).copy_(weights[key])
        if args.inspect:
            activations = {}

            def keep(module, inputs, output):
                activations["before_silu"] = output

            hook = net.native[0].register_forward_hook(keep)
            with torch.autocast("cuda", torch.bfloat16):
                grid = net(z, h, dc.codec.basis, packet, scene, origin, noise)
                rgb = dc.decode(grid)[region]
            err = (rgb - target).square().mean(1)
            loss = err[1:][motion].mean() + 0.2 * err.mean()
            loss.backward()
            hook.remove()
            activation = (
                activations["before_silu"].detach().float()[:, :, 48:-48, 48:-48]
            )
            gradients = {
                key: param.grad.float().norm().item()
                for key, param in net.named_parameters()
                if param.grad is not None
            }
            results.append(
                dict(
                    init=name,
                    loss=loss.item(),
                    gradients=gradients,
                    median_pre_silu=activation.median().item(),
                    pre_silu_below_minus20=float((activation < -20).float().mean()),
                    output_weight_norm=net.native[-1].weight.float().norm().item(),
                )
            )
            continue
        swanlab.init(
            project="shiyan-video",
            name=f"fixed-hand-window-{name}"
            + ("-norm" if args.normalize_output else ""),
            mode="online",
            on_online_error="raise",
            config=dict(
                updates=args.steps,
                packet_values=2048,
                original_frame_start=specs[0]["first_frame"] + 40,
                x=x * 16 + 48,
                y=y * 16 + 48,
                supervision_pixels=96 * 96,
                normalize_output=args.normalize_output,
            ),
        )
        opt = torch.optim.AdamW(
            net.parameters(), lr=0.0006, weight_decay=0.001, fused=True
        )
        for step in range(args.steps + 1):
            with torch.autocast("cuda", torch.bfloat16):
                pred = net(z, h, dc.codec.basis, packet, scene, origin, noise)
                rgb = dc.decode(pred)[region]
            err = (rgb - target).square().mean(1)
            moving = err[1:][motion].mean()
            loss = moving + 0.2 * err.mean()
            if step in (0, 32, 128, 512, 1024, args.steps):
                results.append(
                    dict(
                        init=name,
                        updates=step,
                        moving_pixels=int(motion.sum()),
                        motion_db=-10 * math.log10(moving.item()),
                        full_db=-10 * math.log10(err.mean().item()),
                    )
                )
                np.savez_compressed(
                    args.output / f"{name}-{step}.npz",
                    frames=rgba(rgb.detach()),
                    original=rgba(target),
                )
                print(results[-1], flush=True)
            if step % 32 == 0:
                swanlab.log(
                    dict(
                        train_motion_psnr=-10 * math.log10(moving.item()),
                        train_loss=loss.item(),
                        learning_rate=opt.param_groups[0]["lr"],
                    ),
                    step=step,
                )
            if step < args.steps:
                t = step + 1
                opt.param_groups[0]["lr"] = (
                    0.0006
                    * min(1, t / 64)
                    * (0.12 + 0.44 * (1 + math.cos(math.pi * t / args.steps)))
                )
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1)
                opt.step()
        swanlab.finish()
    (args.output / "scores.json").write_text(json.dumps(results))


if __name__ == "__main__":
    main()
