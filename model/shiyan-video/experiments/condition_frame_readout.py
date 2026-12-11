"""Condition near-collinear frame features and test a direct skip of the real block packet."""

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from allocate_detail_rank import VariableRankProjection, directions
from dense_packet_readout import DensePacketReadout
from fit_frame_context import FrameFeatures, descriptors, normal_update
from full_dense_readout import base_grid, merge_ranks, score_dataset, summarize
from region_prior_grid import RegionalGrids
from scale_local_projection import Corpus, on_gpu
from score_full_train_projection import load_head
from score_sharp_packet import DisplayCodec

METHODS = ("whitened", "packet_skip")


def designs(code, hist, z, p, state, basis, net):
    shared, local = descriptors(code, hist, z, p, state, basis)
    with torch.autocast("cuda", torch.bfloat16):
        learned = net(shared, local, True).float()
    yield "whitened", learned
    pc = ((code - state["mean"]) / state["std"]) @ state["projection"]
    # Four distinct temporal signatures preserve a direct path for every packet component.
    t = torch.arange(4, device=code.device)[:, None] + 0.5
    freq = torch.arange(pc.shape[-1], device=code.device)[None] % 4
    phase = 1 + 0.75 * (torch.pi * t * freq / 4).cos()
    yield "packet_skip", learned + pc[None, :, None, :] * phase


def fit_conditioned(cov, cross, rank, ridge):
    parts = {k: [] for k in ("mean", "energy", "left", "right")}
    for c, r in zip(cov.split(12), cross.split(12)):
        # Covariance is computed with the same squared activity weights as the readout loss.
        c, r = c.double(), r.double()
        n = c[:, -1:, -1:].clamp_min(1e-12)
        mean = c[:, :-1, -1:] / n
        centered = c[:, :-1, :-1] - mean @ c[:, -1:, :-1]
        eig, v = torch.linalg.eigh(centered / n)
        floor = (eig[:, -1:] * 0.0005).clamp_min(1e-5)
        inv = eig.maximum(floor).rsqrt()
        white = (v * inv[:, None, :]) @ v.transpose(1, 2)
        normalized = torch.zeros_like(c)
        # A covariance is positive semidefinite. Rounding in accumulated moments can
        # produce small negative eigenvalues, which whitening would otherwise amplify.
        normalized[:, :-1, :-1] = (
            (v * (eig.clamp_min(0) * inv.square())[:, None, :]) @ v.transpose(1, 2)
        ) * n
        normalized[:, -1:, -1:] = n
        rhs = r.clone()
        rhs[:, :-1] = white @ (r[:, :-1] - mean @ r[:, -1:])
        en, left, right = directions(normalized.float(), rhs.float(), rank, ridge)
        left[:, :-1] = white.float() @ left[:, :-1]
        for name, val in (
            ("mean", mean.squeeze(-1).float()),
            ("energy", en),
            ("left", left.half()),
            ("right", right.half()),
        ):
            parts[name].append(val.cpu())
    return {k: torch.cat(v) for k, v in parts.items()}


def fit(a, c, prior, base, state, basis, net):
    positions = np.array_split(np.arange(2304), a.shards)[a.shard]
    p = torch.as_tensor(positions, device="cuda")
    cov = {k: torch.zeros(len(p), 257, 257, device="cuda") for k in METHODS}
    cross = {k: torch.zeros(len(p), 257, 256, device="cuda") for k in METHODS}
    origins = {}
    ids = c.later({}, False)
    for start in range(0, len(ids), 24):
        ii = ids[start : start + 24]
        code, hist, z = base_grid(c, prior, base, ii, positions, p)
        gate = DensePacketReadout.activity(z, hist[..., -256:])[..., None, None]
        y = (
            on_gpu(c.grids[ii[:, None], positions[None]]).transpose(0, 1) - z
        ).unflatten(-1, (4, 256))
        for key, f in designs(code, hist, z, p, state, basis, net):
            if key not in origins:
                origins[key] = f.mean(dim=(1, 2), keepdim=True)
            x = F.pad(f - origins[key], (0, 1), value=1) * gate
            normal_update(cov[key], cross[key], x, y)
        if start % 3072 == 0:
            print(start, len(ids), flush=True)
    for key in METHODS:
        result = fit_conditioned(cov[key], cross[key], 256, 0.03)
        mean = result.pop("mean") + origins[key][:, 0, 0].cpu()
        torch.save(mean, a.out / f"{key}-mean-{a.shard}.pt")
        torch.save(
            dict(first=int(positions[0]), stop=int(positions[-1]) + 1, **result),
            a.data / f"{a.out.name}-{key}-{a.shard}.pt",
        )
    print("fit", len(ids), flush=True)


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("train", "merge", "score", "report"))
    for key in ("root", "manifest", "data", "base", "condition", "query", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=3)
    a = p.parse_args()
    a.rank = 80
    a.out.mkdir(exist_ok=True)
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    # The mean-centered normal equations need accurate low-variance directions.
    torch.set_float32_matmul_precision("highest")
    if a.action == "merge":
        merge_ranks(a, METHODS)
        return
    c = Corpus(a.data / "grids")
    if a.action == "report":
        summarize(a.out, c.rows, METHODS)
        return
    dc = DisplayCodec(a.root.parent / "cache/decoder.pt", "cuda")
    base = load_head(a.base)
    prior = RegionalGrids(a.data / "region", dc, c.rows)
    basis = F.avg_pool2d(dc.codec.basis, 4).reshape(256, 48)
    state = torch.load(a.condition, map_location="cuda", weights_only=True)
    net = FrameFeatures().cuda().eval()
    net.load_state_dict(torch.load(a.query, map_location="cuda", weights_only=True))
    if a.action == "train":
        fit(a, c, prior, base, state, basis, net)
        return
    heads = {
        k: VariableRankProjection(
            torch.load(a.out / f"{k}-packed.pt", weights_only=True)
        ).cuda()
        for k in METHODS
    }
    means = {
        k: torch.cat(
            [
                torch.load(a.out / f"{k}-mean-{s}.pt", weights_only=True)
                for s in range(a.shards)
            ]
        ).cuda()
        for k in METHODS
    }

    def predict(code, hist, z, p):
        gate = DensePacketReadout.activity(z, hist[..., -256:])[..., None]
        for k, f in designs(code, hist, z, p, state, basis, net):
            x = F.pad(f - means[k][:, None, None], (0, 1), value=1).flatten(1, 2)
            yield k, z + heads[k](x).reshape_as(z) * gate

    score_dataset(a, c, prior, base, dc, METHODS, predict, measure_temporal=True)


if __name__ == "__main__":
    main()
