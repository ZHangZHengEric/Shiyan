"""Test per-frame local features and temporal supervision on the same complete training recordings."""

import argparse
import math
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from allocate_detail_rank import VariableRankProjection, directions
from dense_packet_readout import DensePacketReadout
from full_dense_readout import base_grid, factor, merge_ranks, score_dataset, summarize
from region_prior_grid import RegionalGrids
from scale_local_projection import Corpus, on_gpu
from score_full_train_projection import load_head
from score_sharp_packet import DisplayCodec

METHODS = ("block", "block_diff", "frame", "frame_diff")
SEPARATE = tuple(f"separate_{i}" for i in range(4))
READOUTS = (*METHODS, "frame_edge")
SCORED = (*READOUTS, "separate")


def descriptors(code, hist, z, pos, stats, basis):
    clean = (code - stats["mean"]) / stats["std"]
    global_pc = clean @ stats["projection"][:, :64]
    xy = (torch.stack((pos % 64, pos // 64), -1).float() + 0.5) * 16
    box = code[:, :4] * 8
    uv = (xy[None] - box[:, None, :2]) / (
        box[:, None, 2:] - box[:, None, :2]
    ).clamp_min(1)
    patches = F.unfold(clean[:, 8:].reshape(-1, 8, 15, 17), 3, padding=1).reshape(
        -1, 72, 15, 17
    )
    field = F.grid_sample(
        patches, (uv * 2 - 1)[:, :, None], align_corners=False, padding_mode="border"
    )
    phase = (uv * uv.new_tensor([17, 15])).remainder(1) - 0.5
    field = torch.cat(
        (field[:, :, :, 0].transpose(1, 2).clamp(-5, 5), uv.clamp(-1, 2), phase), -1
    ).transpose(0, 1)
    coarse = z.unflatten(-1, (4, 256))
    history = hist.unflatten(-1, (4, 256))
    previous = history[:, :, -1]
    rgb = coarse @ basis
    mean_rgb = rgb.mean(2)
    previous_rgb = previous @ basis
    past_speed = (previous - history[:, :, -2]) @ basis
    shared = torch.cat(
        (
            global_pc[None].expand(len(pos), -1, -1).clamp(-8, 8),
            field,
            previous_rgb * 5,
            past_speed * 12,
            mean_rgb * 5,
        ),
        -1,
    )
    last = torch.cat((previous_rgb.unsqueeze(2), rgb[:, :, :-1]), 2)
    local = torch.cat(
        (
            (rgb - mean_rgb.unsqueeze(2)) * 24,
            (rgb - last) * 24,
            (coarse - coarse.mean(2, keepdim=True))[..., :32] * 3,
        ),
        -1,
    )
    return shared, local.clamp(-12, 12)


class FrameFeatures(nn.Module):
    def __init__(self):
        super().__init__()
        self.common = nn.Sequential(
            nn.Linear(284, 384),
            nn.LayerNorm(384),
            nn.SiLU(),
            nn.Linear(384, 128),
            nn.LayerNorm(128),
        )
        self.motion = nn.Sequential(
            nn.Linear(128 + 128 + 4, 384),
            nn.LayerNorm(384),
            nn.SiLU(),
            nn.Linear(384, 128),
            nn.LayerNorm(128),
        )
        self.aux = nn.Linear(256, 256)
        self.register_buffer("phase", torch.eye(4))

    def forward(self, shared, local, use_frame):
        app = self.common(shared).unsqueeze(-2).expand(*local.shape[:-1], 128)
        if not use_frame:
            local = local.mean(-2, keepdim=True).expand_as(local)
        phase = self.phase.expand(*local.shape[:-2], 4, 4)
        motion = self.motion(torch.cat((app, local, phase), -1))
        return torch.cat((app, motion), -1)


@torch.no_grad()
def collect(c, prior, base, state, basis):
    rng = np.random.default_rng(2411)
    # Draw from every recording, with uniform and motion-biased grid sites.
    pool = {k: [] for k in ("shared", "local", "target", "gate")}
    for row in c.rows:
        start = row["offset"] + 1
        blocks = rng.choice(
            np.arange(start, start + row["blocks"] - 1),
            min(row["blocks"] - 1, 64),
            replace=False,
        )
        for batch in np.array_split(np.sort(blocks), 4):
            mass = c.mass[batch].astype(np.float64).mean(0) + 1e-6
            pos = np.unique(
                np.r_[
                    rng.choice(2304, 96, replace=False, p=mass / mass.sum()),
                    rng.choice(2304, 64, replace=False),
                ]
            )
            p = torch.as_tensor(pos, device="cuda")
            code, hist, z = base_grid(c, prior, base, batch, pos, p)
            shared, local = descriptors(code, hist, z, p, state, basis)
            target = on_gpu(c.grids[batch[:, None], pos[None]]).transpose(0, 1) - z
            gate = DensePacketReadout.activity(z, hist[..., -256:])
            for name, v in (
                ("shared", shared),
                ("local", local),
                ("gate", gate.unsqueeze(-1)),
                ("target", target.unflatten(-1, (4, 256))),
            ):
                pool[name].append(v.flatten(0, 1).half().cpu())
    return {k: torch.cat(v).cuda() for k, v in pool.items()}


def pretrain(a, c, prior, base, state, basis, net):
    import swanlab

    swanlab.init(
        project="shiyan-video",
        name="shared-appearance-frame-motion-features",
        mode="online",
        on_online_error="raise",
        config=dict(training_recordings=len(c.rows), steps=a.query_steps, seed=2411),
    )
    pool = collect(c, prior, base, state, basis)
    print("feature samples", len(pool["target"]), flush=True)
    opt = torch.optim.AdamW(net.parameters(), lr=0.001, weight_decay=0.001, fused=True)
    for step in range(1, a.query_steps + 1):
        idx = torch.randint(len(pool["target"]), (512,), device="cuda")
        aux_target = pool["target"][idx].float()
        train_gate = pool["gate"][idx].float()[..., None]
        with torch.autocast("cuda", torch.bfloat16):
            features = net(pool["shared"][idx], pool["local"][idx], step % 2 == 0)
            pred = net.aux(features).float() * train_gate
        loss = F.mse_loss(pred, aux_target)
        rate = (
            0.001
            * min(1, step / 80)
            * (0.1 + 0.45 * (1 + math.cos(math.pi * step / a.query_steps)))
        )
        opt.param_groups[0]["lr"] = rate
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1)
        opt.step()
        if step % 64 == 0:
            swanlab.log({"train/grid_mse": loss.item(), "train/lr": rate}, step=step)
    torch.save(net.state_dict(), a.out / "query.pt")
    swanlab.finish()


def normal_update(cov, cross, x, y, weight=1.0):
    x, y = x.flatten(1, 2), y.flatten(1, 2)
    cov.baddbmm_(x.transpose(1, 2), x, alpha=weight)
    cross.baddbmm_(x.transpose(1, 2), y, alpha=weight)


def edge_metric(basis, weight=4.0):
    channels, _, h, w = basis.shape
    dx = basis.diff(dim=-1).flatten(1)
    dy = basis.diff(dim=-2).flatten(1)
    eye = torch.eye(channels, device=basis.device)
    gram = eye + 0.5 * weight * (w / (w - 1) * (dx @ dx.T) + h / (h - 1) * (dy @ dy.T))
    return torch.linalg.cholesky(gram)


def fit_edge(cov, cross, metric, rank, ridge):
    result = {"energy": [], "left": [], "right": []}
    for cc, xy in zip(cov.split(16), cross.split(16)):
        en, left, transformed = directions(cc, xy @ metric, rank, ridge)
        right = torch.linalg.solve_triangular(
            metric.T, transformed.transpose(1, 2), upper=True
        ).transpose(1, 2)
        for k, t in (("energy", en), ("left", left.half()), ("right", right.half())):
            result[k].append(t.cpu())
    return {k: torch.cat(v) for k, v in result.items()}


@torch.no_grad()
def fit(a, c, prior, base, state, basis, net, ids, metric):
    pos = np.array_split(np.arange(2304), a.shards)[a.shard]
    p = torch.as_tensor(pos, device="cuda")
    cov = {k: torch.zeros(len(pos), 257, 257, device="cuda") for k in METHODS}
    cross = {k: torch.zeros(len(pos), 257, 256, device="cuda") for k in METHODS}
    # Refit the previous 850-block independent-head control on every training block.
    plain_cov = torch.zeros_like(cov["block"])
    plain_cross = torch.zeros(len(pos), 257, 1024, device="cuda")
    for first in range(0, len(ids), 24):
        batch = ids[first : first + 24]
        code, hist, z = base_grid(c, prior, base, batch, pos, p)
        y = (on_gpu(c.grids[batch[:, None], pos[None]]).transpose(0, 1) - z).unflatten(
            -1, (4, 256)
        )
        gate = DensePacketReadout.activity(z, hist[..., -256:])[..., None, None]
        global_pc = ((code - state["mean"]) / state["std"]) @ state["projection"]
        plain = F.pad(global_pc, (0, 1), value=1)[None] * gate.squeeze(-1)
        plain_cov.baddbmm_(plain.transpose(1, 2), plain)
        plain_cross.baddbmm_(plain.transpose(1, 2), y.flatten(-2))
        shared, local = descriptors(code, hist, z, p, state, basis)
        for key in ("block", "frame"):
            with torch.autocast("cuda", torch.bfloat16):
                x = net(shared, local, key == "frame")
            x = F.pad(x.float(), (0, 1), value=1.0) * gate
            normal_update(cov[key], cross[key], x, y)
            normal_update(
                cov[key + "_diff"],
                cross[key + "_diff"],
                x.diff(dim=2),
                y.diff(dim=2),
                4 / 3,
            )
        if first % 3072 == 0:
            print(first, len(ids), flush=True)
    for key in ("block", "frame"):
        cov[key + "_diff"] += cov[key]
        cross[key + "_diff"] += cross[key]
    for key in METHODS:
        result = factor(cov[key], cross[key], min(256, 4 * a.rank), a.ridge)
        torch.save(
            dict(first=int(pos[0]), stop=int(pos[-1]) + 1, **result),
            a.data / f"{a.out.name}-{key}-{a.shard}.pt",
        )
    fine = fit_edge(cov["frame"], cross["frame"], metric, min(256, 4 * a.rank), a.ridge)
    torch.save(
        dict(first=int(pos[0]), stop=int(pos[-1]) + 1, **fine),
        a.data / f"{a.out.name}-frame_edge-{a.shard}.pt",
    )
    for name, rhs in zip(SEPARATE, plain_cross.chunk(4, dim=-1)):
        result = factor(plain_cov, rhs, 80, a.ridge)
        torch.save(
            dict(first=int(pos[0]), stop=int(pos[-1]) + 1, **result),
            a.data / f"{a.out.name}-{name}-{a.shard}.pt",
        )
    print("fit", len(ids), flush=True)


@torch.inference_mode()
def evaluate(a, c, prior, base, state, basis, net, dc):
    branches = {
        k: VariableRankProjection(
            torch.load(a.out / f"{k}-packed.pt", weights_only=True)
        ).cuda()
        for k in READOUTS
    }

    separate = [
        VariableRankProjection(
            torch.load(a.out / f"{name}-packed.pt", weights_only=True)
        ).cuda()
        for name in SEPARATE
    ]

    def predict(code, hist, z, p):
        shared, local = descriptors(code, hist, z, p, state, basis)
        gate = DensePacketReadout.activity(z, hist[..., -256:])[..., None]
        pc = ((code - state["mean"]) / state["std"]) @ state["projection"]
        plain = F.pad(pc, (0, 1), value=1)[None].expand(len(p), -1, -1)
        yield (
            "separate",
            z + torch.cat([branch(plain) for branch in separate], -1) * gate,
        )
        for key in ("block", "frame"):
            with torch.autocast("cuda", torch.bfloat16):
                x = net(shared, local, key == "frame")
            x = F.pad(x.float(), (0, 1), value=1.0).flatten(1, 2)
            names = (
                (key, key + "_diff", "frame_edge")
                if key == "frame"
                else (key, key + "_diff")
            )
            for name in names:
                yield name, z + branches[name](x).reshape_as(z) * gate

    score_dataset(a, c, prior, base, dc, SCORED, predict, measure_temporal=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action", choices=("pretrain", "train", "merge", "score", "report")
    )
    for key in ("root", "manifest", "data", "base", "condition", "out"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=3)
    parser.add_argument("--rank", type=int, default=80)
    parser.add_argument("--ridge", type=float, default=0.03)
    parser.add_argument("--query-steps", type=int, default=1536)
    a = parser.parse_args()
    a.out.mkdir(exist_ok=True)
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.manual_seed(2411)
    torch.set_float32_matmul_precision("high")
    if a.action == "merge":
        merge_ranks(a, READOUTS)
        a.rank = 20
        merge_ranks(a, SEPARATE)
        return
    c = Corpus(a.data / "grids")
    if a.action == "report":
        summarize(a.out, c.rows, SCORED)
        return
    ids = c.later({}, False)
    dc = DisplayCodec(a.root.parent / "cache/decoder.pt", "cuda")
    base = load_head(a.base)
    prior = RegionalGrids(a.data / "region", dc, c.rows)
    state = torch.load(a.condition, weights_only=True, map_location="cuda")
    basis = F.avg_pool2d(dc.codec.basis, 4).reshape(256, 48)
    net = FrameFeatures().cuda()
    if a.action == "pretrain":
        pretrain(a, c, prior, base, state, basis, net)
        return
    net.load_state_dict(torch.load(a.out / "query.pt", weights_only=True))
    net.eval()
    if a.action == "train":
        fit(a, c, prior, base, state, basis, net, ids, edge_metric(dc.codec.basis))
    else:
        evaluate(a, c, prior, base, state, basis, net, dc)


if __name__ == "__main__":
    main()
