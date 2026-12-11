"""Fit position-specific low-rank readouts and measure native supervision coverage."""

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from allocate_detail_rank import VariableRankProjection, directions, pack
from score_sharp_packet import DisplayCodec
from train_native_texture import evaluate, gpu, prepare


def crop_visits(data, index, specs, updates=4096):
    rng = np.random.default_rng(791)
    counts = np.zeros((len(data), 36, 64), dtype=np.int32)
    queue = []
    for _ in range(updates):
        if not queue:
            queue = list(
                np.array_split(rng.permutation(len(data)), math.ceil(len(data) / 8))
            )[::-1]
        for i in queue.pop():
            site = rng.choice(2304, p=0.85 * data[i]["mass"] + 0.15 / 2304)
            y = np.clip(site // 64 - 5 + rng.integers(-2, 3), 0, 24) + 3
            x = np.clip(site % 64 - 5 + rng.integers(-2, 3), 0, 52) + 3
            counts[i, y : y + 6, x : x + 6] += 1
    pixels = covered = exposures = 0
    for selected, spec in zip(index, specs):
        x, y, r, b = [
            round(v * n) for v, n in zip(spec["relative_box"], (1024, 576, 1024, 576))
        ]
        for i in selected:
            frames = data[i]["original"][:, y:b, x:r].astype(np.float32)
            motion = np.abs(np.diff(frames.mean(-1), axis=0)) >= 5
            visits = counts[i][
                np.arange(y, b)[:, None] // 16, np.arange(x, r)[None, :] // 16
            ]
            exposures += (motion * visits).sum()
            covered += (motion * (visits > 0)).sum()
            pixels += motion.sum()
    return counts, dict(
        cells_ever_seen=float((counts > 0).mean()),
        mean_visits=float(counts.mean()),
        hand_motion_pixels=int(pixels),
        hand_motion_ever_seen=float(covered / pixels),
        hand_motion_mean_visits=float(exposures / pixels),
    )


class DensePacketReadout(nn.Module):
    """Decode a shared block condition with learned spatial matrices and a causal activity gate."""

    def __init__(self, mean, scale, projection, left, right):
        super().__init__()
        for name, value in (
            ("mean", mean),
            ("scale", scale),
            ("projection", projection),
            ("left", left),
            ("right", right),
        ):
            self.register_buffer(name, value)

    @staticmethod
    def activity(z, previous):
        native = z.reshape(*z.shape[:-1], 4, 256)
        change = (
            (native.float() - previous.float().unsqueeze(-2))
            .square()
            .mean((-2, -1))
            .sqrt()
        )
        return (change / 0.2).clamp(0.025, 2)

    def forward(self, z, previous, packet):
        if z.shape[1:] != (36, 64, 1024):
            raise ValueError("this native-grid experiment expects a 36×64×1024 grid")
        condition = ((packet.float() - self.mean) / self.scale) @ self.projection
        condition = F.pad(condition, (0, 1), value=1)
        with torch.autocast("cuda", enabled=False):
            coeff = torch.einsum("bd,pdr->bpr", condition.float(), self.left.float())
            delta = torch.einsum("bpr,prc->bpc", coeff, self.right.float()).reshape_as(
                z
            )
        return z.float() + delta * self.activity(z, previous)[..., None]


def packet_features(data, features):
    packet = gpu(np.stack([item["packet"] for item in data])).float()
    mean = packet.mean(0)
    scale = packet.std(0).clamp_min(0.01)
    normalized = (packet - mean) / scale
    # All training packets enter the shared PCA once. No record index enters inference.
    _, singular, vh = torch.linalg.svd(normalized, full_matrices=False)
    projection = (
        vh[:features]
        * (math.sqrt(len(packet)) / singular[:features].clamp_min(0.01))[:, None]
    ).T.contiguous()
    design = F.pad(normalized @ projection, (0, 1), value=1)
    return mean, scale, projection, design


def fit_matrices(design, residual, gate, count, rank, ridge, adaptive):
    energy, left, right = [], [], []
    maximum = min(4 * rank, design.shape[1]) if adaptive else rank
    for start in range(0, residual.shape[1], 16):
        stop = start + 16
        weights = count[:, start:stop].T.unsqueeze(-1).float().sqrt()
        x = design[None] * gate[:, start:stop].T[..., None] * weights
        y = residual[:, start:stop].transpose(0, 1).float() * weights
        e, lft, rgt = directions(
            x.transpose(1, 2) @ x, x.transpose(1, 2) @ y, maximum, ridge
        )
        energy.append(e.cpu())
        left.append(lft.half().cpu())
        right.append(rgt.half().cpu())
    if adaptive:
        return pack(torch.cat(energy), torch.cat(left), torch.cat(right), rank)
    return dict(left=torch.cat(left), right=torch.cat(right))


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "manifest", "weights", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("--features", type=int, default=128)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--ridge", type=float, default=0.03)
    p.add_argument("--coverage", choices=("all", "observed"), default="all")
    p.add_argument("--adaptive", action="store_true")
    p.add_argument("--frame-groups", type=int, choices=(1, 2, 4), default=1)
    args = p.parse_args()
    if args.frame_groups > 1 and not args.adaptive:
        p.error("grouped comparison uses adaptive rank allocation")
    args.out.mkdir()
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    dc = DisplayCodec(args.root.parent / "cache/decoder.pt", "cuda")
    data, index, specs = prepare(args.root, args.manifest, args.weights, dc, True)
    counts, coverage = crop_visits(data, index, specs)
    mean, scale, projection, design = packet_features(data, args.features)
    residual = torch.empty((len(data), 2304, 1024), device="cuda", dtype=torch.float16)
    gate = torch.empty(residual.shape[:2], device="cuda")
    for i, d in enumerate(data):
        t = gpu(d["original"]).permute(0, 3, 1, 2).float() / 255
        with torch.autocast("cuda", torch.bfloat16):
            truth = dc.codec.encode_blocks(t[None])[0][:, 0]
        z = gpu(d["z"]).float()
        residual[i] = (truth.float().reshape_as(z) - z).flatten(0, 1)
        gate[i] = DensePacketReadout.activity(z, gpu(d["hist"])).flatten()
    count = gpu((counts.reshape(len(data), -1) > 0).astype("f"))
    if args.coverage == "all":
        count.fill_(1)
    import swanlab

    name = f"dense-native-{args.coverage}-pc{args.features}-rank{args.rank}-ridge{args.ridge:g}"
    if args.adaptive:
        name += "-adaptive"
    if args.frame_groups > 1:
        name += f"-groups{args.frame_groups}"
    swanlab.init(
        project="shiyan-video",
        name=name,
        mode="online",
        on_online_error="raise",
        config=dict(
            blocks=len(data),
            packet=2048,
            features=args.features,
            rank=args.rank,
            ridge=args.ridge,
            coverage=args.coverage,
            frame_groups=args.frame_groups,
        ),
    )
    groups = [
        fit_matrices(design, group, gate, count, args.rank, args.ridge, args.adaptive)
        for group in residual.chunk(args.frame_groups, dim=-1)
    ]
    del residual, gate, count
    core = (
        mean.numel()
        + scale.numel()
        + projection.numel()
        + sum(g["left"].numel() + g["right"].numel() for g in groups)
    )
    if args.adaptive:
        branches = [VariableRankProjection(group).cuda() for group in groups]
        state = dict(mean=mean.cpu(), scale=scale.cpu(), projection=projection.cpu())
        if len(groups) == 1:
            state.update(groups[0])
        else:
            state["groups"] = groups
        ranks = torch.cat([g["ranks"] for g in groups])
        coverage.update(
            rank_min=int(ranks.min()),
            rank_median=float(ranks.float().median()),
            rank_max=int(ranks.max()),
        )

        def sample(z, h, d, seed):
            x = F.pad(
                ((gpu(d["packet"])[None].float() - mean) / scale) @ projection,
                (0, 1),
                value=1,
            )
            with torch.autocast("cuda", enabled=False):
                local = x.expand(2304, -1, -1).float()
                delta = torch.cat(
                    [branch(local) for branch in branches], dim=-1
                ).reshape_as(z)
            return z.float() + delta * DensePacketReadout.activity(z, h)[..., None]
    else:
        net = DensePacketReadout(
            mean, scale, projection, groups[0]["left"].cuda(), groups[0]["right"].cuda()
        )
        state = net.state_dict()

        def sample(z, h, d, seed):
            return net(z, h, gpu(d["packet"])[None])

    torch.save(
        dict(
            model=state,
            shape=[36, 64],
            packet=2048,
            adaptive=args.adaptive,
            frame_groups=args.frame_groups,
        ),
        args.out / "weights.pt",
    )

    res = evaluate(
        None, data, index, specs, dc, args.out / "evaluation", True, sample_fn=sample
    )
    scene = res["scene"]
    metrics = dict(
        hand_db=res["hand_db"]["frames"],
        scene_motion_db=10
        * math.log10(scene["motion_pixels"] / scene["frames_motion_sse"]),
        scene_full_db=10 * math.log10(scene["pixels"] / scene["frames_sse"]),
        learned_and_normalization_values=core,
        **coverage,
    )
    swanlab.log(metrics, step=1)
    (args.out / "summary.json").write_text(json.dumps(metrics))
    print(metrics, flush=True)
    swanlab.finish()


if __name__ == "__main__":
    main()
