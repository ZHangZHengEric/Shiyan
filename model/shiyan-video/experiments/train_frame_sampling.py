"""Compare block sampling and signed-difference supervision in a trainable visual refinement head."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import swanlab
import torch
from torch.nn import functional as F

from dense_packet_readout import DensePacketReadout
from fit_frame_context import FrameFeatures, descriptors
from full_dense_readout import base_grid
from pretrain_visual import read_frames
from region_prior_grid import RegionalGrids
from scale_local_projection import Corpus, on_gpu
from score_full_train_projection import load_head
from score_sharp_packet import DisplayCodec


def specs(root):
    return [
        torch.load(
            root.parent / "cache" / f"clip-{i}.pt", mmap=True, weights_only=True
        )["spec"]
        for i in range(3)
    ]


@torch.no_grad()
def pool_data(c, prior, base, state, basis, clips):
    rng = np.random.default_rng(3451)
    pool = {k: [] for k in ("shared", "local", "gate", "target", "activity", "rich")}
    block_count = 0
    rich_blocks = 0
    for row in c.rows:
        ids = row["offset"] + np.arange(1, row["blocks"])
        # For this recording, rank blocks by mean absolute within-block brightness change.
        score = c.mass[ids].mean(axis=-1, dtype=np.float32)
        rich = np.zeros(len(ids), dtype=bool)
        rich[np.argsort(score, kind="stable")[-math.ceil(len(ids) / 4) :]] = True
        chosen = rng.choice(ids, min(64, len(ids)), replace=False)
        for clip in clips:
            if Path(row["file"]).name == clip["file"]:
                chosen = np.union1d(
                    chosen, row["offset"] + clip["first_frame"] // 4 + 1 + np.arange(17)
                )
        for batch in np.array_split(np.sort(chosen), math.ceil(len(chosen) / 16)):
            activity = c.mass[batch].mean(axis=0, dtype=np.float64) + 1e-8
            prob = 0.5 / len(activity) + 0.5 * activity / activity.sum()
            sites = rng.choice(2304, 160, replace=False, p=prob)
            pos = torch.as_tensor(sites, device="cuda")
            code, hist, z = base_grid(c, prior, base, batch, sites, pos)
            shared, local = descriptors(code, hist, z, pos, state, basis)
            gt = on_gpu(c.grids[batch[:, None], sites[None]]).transpose(0, 1)
            gt = gt.unflatten(-1, (4, 256))
            # Use true frame changes only to construct the optional auxiliary loss.
            rms = gt.diff(dim=2).square().mean(-1).div(3).sqrt().mul(255)
            rich_rows = torch.as_tensor(rich[batch - ids[0]], device="cuda")
            for name, x in (
                ("shared", shared),
                ("local", local),
                ("gate", DensePacketReadout.activity(z, hist[..., -256:])),
                ("target", gt - z.unflatten(-1, (4, 256))),
                ("activity", ((rms - 3) / 12).clamp(0, 1)),
            ):
                pool[name].append(x.flatten(0, 1).half().cpu())
            pool["rich"].append(rich_rows.expand(len(sites), -1).reshape(-1).cpu())
            block_count += len(batch)
            rich_blocks += int(rich_rows.sum())
    return {k: torch.cat(v).cuda() for k, v in pool.items()}, (block_count, rich_blocks)


def correction(net, shared, local, gate):
    with torch.autocast("cuda", torch.bfloat16):
        value = net.aux(net(shared, local, True))
    return value.float() * gate[..., None, None]


def gradient_balance(net, pool):
    # Both terms contribute to the same mean squared error on the same batch.
    rng = torch.Generator(device="cuda").manual_seed(641)
    ix = torch.randint(len(pool["rich"]), (4096,), generator=rng, device="cuda")
    out = correction(
        net, pool["shared"][ix], pool["local"][ix], pool["gate"][ix].float()
    )
    frame_error = (out[:, 1:] - pool["target"][ix, 1:].float()).square().mean(-1)
    moving = pool["activity"][ix] > 0
    params = tuple(net.motion.parameters())
    signals = []
    for mask in (moving, ~moving):
        grad = torch.autograd.grad(
            (frame_error * mask).mean(), params, retain_graph=True
        )
        signals.append(torch.cat([g.detach().flatten() for g in grad]))
    a, b = signals
    return {
        "changed_fraction": moving.float().mean().item(),
        "changed_gradient_norm": a.norm().item(),
        "quiet_gradient_norm": b.norm().item(),
        "changed_quiet_cosine": F.cosine_similarity(a, b, dim=0).item(),
    }


def train_arm(a, pool, name, mixed, temporal):
    torch.manual_seed(8301)
    net = FrameFeatures().cuda().train()
    net.load_state_dict(torch.load(a.query, weights_only=True))
    opt = torch.optim.AdamW(net.parameters(), lr=0.0008, weight_decay=0.001, fused=True)
    rich = pool["rich"].nonzero().flatten()
    rng = torch.Generator(device="cuda").manual_seed(1772)
    chosen_rich = 0
    for step in range(1, a.steps + 1):
        u = torch.randint(len(pool["rich"]), (512,), generator=rng, device="cuda")
        v = rich[torch.randint(len(rich), (256,), generator=rng, device="cuda")]
        if mixed:
            u[256:] = v
        pred = correction(
            net, pool["shared"][u], pool["local"][u], pool["gate"][u].float()
        )
        err = pred - pool["target"][u].float()
        grid_loss = err.square().mean()
        weight = pool["activity"][u].float()
        change_loss = (
            err.diff(dim=1).square().mean(-1) * weight
        ).sum() / weight.sum().clamp_min(1.0)
        loss = grid_loss + change_loss if temporal else grid_loss
        lr = (
            0.0008
            * min(step / 64, 1)
            * (0.1 + 0.45 * (1 + math.cos(math.pi * step / a.steps)))
        )
        opt.param_groups[0]["lr"] = lr
        opt.zero_grad(set_to_none=True)
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(net.parameters(), 1)
        opt.step()
        chosen_rich += int(pool["rich"][u].sum())
        if step == 1 or step % 128 == 0 or step == a.steps:
            swanlab.log(
                {
                    f"{name}/{k}": val
                    for k, val in {
                        "grid_mse": grid_loss.item(),
                        "change_mse": change_loss.item(),
                        "lr": lr,
                        "grad_norm": float(grad),
                        "rich_fraction": chosen_rich / (step * 512),
                    }.items()
                },
                step=step,
            )
    torch.save(net.state_dict(), a.out / f"{name}.pt")
    return net.eval(), chosen_rich / (a.steps * 512)


@torch.inference_mode()
def evaluate(a, c, prior, base, dc, state, basis, models, clips):
    scores = {}
    sites = np.arange(2304)
    pos = torch.as_tensor(sites, device="cuda")
    for i, spec in enumerate(clips):
        row = c.by_file[spec["file"]]
        start = spec["first_frame"] // 4 + 1
        x, y, r, b = [
            round(v * s) for v, s in zip(spec["relative_box"], (1024, 576, 1024, 576))
        ]
        rgb = read_frames(
            a.manifest.parent / row["file"], start * 4, 68, native=True, max_edge=1024
        )
        frames = torch.as_tensor(rgb).unflatten(0, (-1, 4)).permute(0, 1, 4, 2, 3)
        panels = {}
        for first in range(0, 17, 4):
            gt = frames[first : first + 4].cuda().float() / 255
            ids = row["offset"] + start + np.arange(first, first + len(gt))
            code, hist, z = base_grid(c, prior, base, ids, sites, pos)
            shared, local = descriptors(code, hist, z, pos, state, basis)
            gate = DensePacketReadout.activity(z, hist[..., -256:])
            moving = gt.mean(2).diff(dim=1).abs() >= 5 / 255
            hand = moving[..., y:b, x:r]
            grids = {"initial": z, "codec": on_gpu(c.grids[ids]).transpose(0, 1)}
            for k, net in models.items():
                grids[k] = z + correction(net, shared, local, gate).flatten(-2)
            for name, grid in grids.items():
                im = dc.decode(
                    grid.transpose(0, 1).reshape(-1, 36, 64, 1024)
                ).reshape_as(gt)
                sq = (im - gt).square().mean(2)
                diff = im.diff(dim=1).permute(0, 1, 3, 4, 2)[..., y:b, x:r, :][hand]
                true_diff = gt.diff(dim=1).permute(0, 1, 3, 4, 2)[..., y:b, x:r, :][
                    hand
                ]
                s = scores.setdefault(name, {})
                for k, val in (
                    ("hand", sq[:, 1:, ..., y:b, x:r][hand]),
                    ("motion", sq[:, 1:][moving]),
                    ("static", sq[:, 1:][~moving]),
                    ("full", sq),
                ):
                    s[k + "_sum"] = (
                        s.get(k + "_sum", 0) + val.sum(dtype=torch.float64).item()
                    )
                    s[k + "_n"] = s.get(k + "_n", 0) + val.numel()
                for k, v in (
                    ("power", diff.square()),
                    ("target", true_diff.square()),
                    ("dot", diff * true_diff),
                ):
                    s[k] = s.get(k, 0) + v.sum(dtype=torch.float64).item()
                crop = im[..., y:b, x:r].flatten(0, 1).permute(0, 2, 3, 1)
                panels.setdefault(name, []).append(
                    crop.clamp(0, 1).mul(255).round().byte().cpu().numpy()
                )
        np.savez_compressed(
            a.out / f"clip-{i}.npz",
            original=rgb[:, y:b, x:r],
            **{k: np.concatenate(v) for k, v in panels.items()},
        )
    result = {}
    for name, s in scores.items():
        assert s["hand_n"] == 536220
        result[name] = {
            k + "_db": 10 * math.log10(s[k + "_n"] / s[k + "_sum"])
            for k in ("hand", "motion", "static", "full")
        }
        result[name].update(
            hand_change_ratio=math.sqrt(s["power"] / s["target"]),
            hand_change_cos=s["dot"] / math.sqrt(s["power"] * s["target"]),
        )
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "manifest", "data", "base", "condition", "query", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--steps", type=int, default=1024)
    a = p.parse_args()
    a.out.mkdir(exist_ok=True)
    torch.set_num_threads(1)
    c = Corpus(a.data / "grids")
    dc = DisplayCodec(a.root.parent / "cache/decoder.pt", "cuda")
    prior = RegionalGrids(a.data / "region", dc, c.rows)
    base = load_head(a.base)
    basis = F.avg_pool2d(dc.codec.basis, 4).reshape(256, 48)
    state = torch.load(a.condition, weights_only=True, map_location="cuda")
    clips = specs(a.root)
    pool, counts = pool_data(c, prior, base, state, basis, clips)
    print("training pool", counts, len(pool["rich"]), flush=True)
    config = dict(
        steps=a.steps,
        blocks=counts[0],
        rich_blocks=counts[1],
        grid_examples=len(pool["rich"]),
        recordings=len(c.rows),
    )
    initial = FrameFeatures().cuda().eval()
    initial.load_state_dict(torch.load(a.query, weights_only=True))
    models = {"start": initial}
    gradients = {"start": gradient_balance(initial, pool)}
    for mixed in (False, True):
        for temporal in (False, True):
            name = ("mix" if mixed else "uniform") + ("_diff" if temporal else "_mse")
            swanlab.init(
                project="shiyan-video",
                name=f"frame-motion-{name}",
                mode="online",
                on_online_error="raise",
                config=config,
            )
            models[name], frac = train_arm(a, pool, name, mixed, temporal)
            gradients[name] = gradient_balance(models[name], pool)
            swanlab.log(
                {f"gradient/{k}": v for k, v in gradients[name].items()},
                step=a.steps + 1,
            )
            config[name + "_sampled_rich_fraction"] = frac
            swanlab.finish()
            print("trained", name, frac, flush=True)
    del pool
    scores = evaluate(a, c, prior, base, dc, state, basis, models, clips)
    (a.out / "summary.json").write_text(
        json.dumps(dict(config=config, scores=scores, gradients=gradients), indent=2)
    )
    print(scores, flush=True)
    swanlab.init(
        project="shiyan-video",
        name="frame-motion-sampling-eval",
        mode="online",
        on_online_error="raise",
        config=config,
    )
    swanlab.log(
        {
            f"train/{k}_{metric}": v
            for k, s in scores.items()
            for metric, v in s.items()
        },
        step=a.steps,
    )
    swanlab.finish()


if __name__ == "__main__":
    main()
