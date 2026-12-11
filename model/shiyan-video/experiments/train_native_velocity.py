"""Learn residual texture from local visual noise without transmitting additional target values."""

import argparse
import math
from pathlib import Path

import cv2
import numpy as np
import torch

from native_residual_velocity import ResidualVelocity
from score_sharp_packet import DisplayCodec
from train_native_texture import draw, evaluate, gpu, prepare


@torch.inference_mode()
def calibrate(net, data, dc):
    rng = np.random.default_rng(818)
    ss = torch.zeros(256, device="cuda", dtype=torch.float64)
    n = 0
    for _ in range(128):
        ids = rng.choice(len(data), min(8, len(data)), replace=False)
        z, h, t, _ = draw(data, ids, rng)
        with torch.autocast("cuda", torch.bfloat16):
            true = dc.codec.encode_blocks(t)[0][:, 0].float()
        base = net.planes(z)
        ref = h.permute(0, 3, 1, 2)[:, None].expand(-1, 4, -1, -1, -1).reshape_as(base)
        diff = (net.planes(true) - base) / net.activity(base, ref)
        ss += diff.square().sum((0, 2, 3), dtype=torch.float64)
        n += diff.numel() // 256
    net.scale.copy_((ss / n).sqrt().clamp_min(0.003))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ["root", "manifest", "weights", "out"]:
        p.add_argument(key, type=Path)
    p.add_argument("--steps", type=int, default=8192)
    p.add_argument("--batch", type=int, default=12)
    p.add_argument("--small", action="store_true")
    a = p.parse_args()
    a.out.mkdir()
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    torch.manual_seed(4926)
    dc = DisplayCodec(a.root.parent / "cache/decoder.pt", "cuda")
    dc.refine.requires_grad_(False)
    data, panels, specs = prepare(a.root, a.manifest, a.weights, dc, not a.small)
    net = ResidualVelocity().cuda()
    calibrate(net, data, dc)
    print(
        "scales",
        float(net.scale.min()),
        float(net.scale.median()),
        float(net.scale.max()),
        flush=True,
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.0005, fused=True, weight_decay=0.001)
    rng = np.random.default_rng(5217)
    nrng = torch.Generator(device="cuda").manual_seed(641)
    import swanlab

    swanlab.init(
        project="shiyan-video",
        name=f"native-texture-velocity-{len(data)}",
        mode="online",
        on_online_error="raise",
        config=dict(
            steps=a.steps,
            blocks=len(data),
            packet_values=2048,
            batch=a.batch,
            synthesis_parameters=sum(p.numel() for p in net.parameters()),
            target="cosine VP velocity of native texture residual",
            shared_noise_covariance=0.5,
        ),
    )
    order = []
    count = 0
    for step in range(1, a.steps + 1):
        if not order:
            order = list(
                np.array_split(
                    rng.permutation(len(data)), math.ceil(len(data) / a.batch)
                )
            )[::-1]
        ids = order.pop()
        z, h, truth, origin = draw(data, ids, rng)
        b, gh, gw, _ = z.shape
        packet = gpu(np.stack([data[i]["packet"] for i in ids])).float()
        scene = gpu(np.stack([data[i]["scene"] for i in ids])).float()
        t = torch.rand(b, device="cuda", generator=nrng)
        c = (t * math.pi / 2).cos().repeat_interleave(4)[:, None, None, None]
        s = (t * math.pi / 2).sin().repeat_interleave(4)[:, None, None, None]
        with torch.autocast("cuda", torch.bfloat16):
            cond = net.condition(z, h, packet, scene, origin)
            grid = dc.codec.encode_blocks(truth)[0][:, 0].float()
            clean = net.planes(grid - z) / (
                net.scale[None, :, None, None] * cond["gate"]
            )
            eps = net.noise(b, gh, gw, z.device, nrng)
            state = c * clean + s * eps
            pred = net.field(state, t, cond)
        target = c * eps - s * clean
        loss = (pred - target).square()[:, :, 2:-2, 2:-2].mean()
        lr = (
            0.0005
            * min(1, step / 128)
            * (0.12 + 0.44 * (1 + math.cos(math.pi * step / a.steps)))
        )
        opt.param_groups[0]["lr"] = lr
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        count += len(ids)
        if step % 32 == 0:
            swanlab.log(
                {
                    "train/velocity_mse": loss.item(),
                    "train/lr": lr,
                    "train/epoch": count / len(data),
                },
                step=step,
            )
        if step in (512, 2048, a.steps):
            torch.save(
                dict(model=net.state_dict(), step=step), a.out / f"weights-{step}.pt"
            )
            arms = (
                [(4, 1.0, 257)]
                if step != a.steps
                else [
                    (1, 1.0, 257),
                    (2, 1.0, 257),
                    (4, 1.0, 257),
                    (8, 1.0, 257),
                    (4, 0.5, 257),
                    (4, 0.0, 257),
                    (4, 1.0, 3821),
                ]
            )
            for steps, temperature, seed in arms:
                dest = a.out / f"step-{step}-n{steps}-temp{temperature:g}-seed{seed}"

                def sample(z, h, item, tseed):
                    cond = net.condition(
                        z,
                        h,
                        gpu(item["packet"])[None].float(),
                        gpu(item["scene"])[None].float(),
                        z.new_zeros(1, 2),
                    )
                    return net.sample(z, cond, tseed, steps, temperature)

                all_data = (
                    step == a.steps and steps == 4 and temperature == 1 and seed == 257
                )
                res = evaluate(
                    net,
                    data,
                    panels,
                    specs,
                    dc,
                    dest,
                    all_data,
                    seed=seed,
                    sample_fn=sample,
                )
                print(
                    "score",
                    step,
                    steps,
                    temperature,
                    seed,
                    res["blocks"],
                    res["hand_db"],
                    flush=True,
                )
                swanlab.log(
                    {
                        f"train/hand_db_n{steps}_temp{temperature:g}_seed{seed}": res[
                            "hand_db"
                        ]["frames"]
                    },
                    step=step,
                )
    swanlab.finish()


if __name__ == "__main__":
    main()
