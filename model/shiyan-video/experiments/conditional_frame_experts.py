"""Fit content-routed frame readouts to every train block, with fixed input and two capacity budgets."""

import argparse
import math
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from allocate_detail_rank import VariableRankProjection, pack
from dense_packet_readout import DensePacketReadout
from fit_frame_context import FrameFeatures, descriptors
from full_dense_readout import base_grid, factor, score_dataset, summarize
from region_prior_grid import RegionalGrids
from scale_local_projection import Corpus, on_gpu
from score_full_train_projection import load_head
from score_sharp_packet import DisplayCodec

BUDGETS = {"experts_8": 8, "experts_24": 24}
SITES = np.array(
    [
        r * 64 + c
        for r in (3, 8, 13, 18, 23, 28, 33)
        for c in (3, 10, 17, 24, 31, 38, 45, 52, 59)
    ]
)


def keys(code, hist_last, stats, rgb_basis):
    pc = ((code - stats["mean"]) / stats["std"]) @ stats["projection"][:, :64]
    color = hist_last @ rgb_basis
    return pc.clamp(-6, 6), color.flatten(1)


def normalized_keys(pc, color, route):
    color = ((color - route["color_mean"]) / route["color_std"]).clamp(-5, 5)
    return torch.cat(
        (pc / math.sqrt(pc.shape[1]), color / math.sqrt(color.shape[1])), 1
    )


def partition(keys, leaves):
    if leaves < 2 or leaves & (leaves - 1):
        raise ValueError("the balanced binary router requires a power of two leaves")
    nodes = [torch.arange(len(keys), device=keys.device)]
    normals, thresholds = [], []
    while len(nodes) < leaves:
        next_level = []
        for ids in nodes:
            x = keys[ids]
            centered = x - x.mean(0)
            _, v = torch.linalg.eigh(centered.T @ centered)
            direction = v[:, -1]
            projection = x @ direction
            threshold = projection.median()
            right = projection > threshold
            if min(int(right.sum()), int((~right).sum())) < 2:
                raise ValueError(
                    "the training contexts in this node cannot be separated"
                )
            normals.append(direction)
            thresholds.append(threshold)
            next_level.extend((ids[~right], ids[right]))
        nodes = next_level
    return torch.stack(normals), torch.stack(thresholds)


def route_keys(x, route):
    node = torch.zeros(len(x), dtype=torch.long, device=x.device)
    first_leaf = len(route["thresholds"])
    for _ in range(first_leaf.bit_length()):
        sign = ((x * route["normals"][node]).sum(1) > route["thresholds"][node]).long()
        node = 2 * node + 1 + sign
    return node - first_leaf


def calibrate(a, c, ids, state, rgb_basis, net):
    all_pc, all_color = [], []
    for i in range(0, len(ids), 256):
        b = ids[i : i + 256]
        pc, color = keys(
            on_gpu(c.codes[b]),
            on_gpu(c.grids[b[:, None] - 1, SITES[None], -256:]),
            state,
            rgb_basis,
        )
        all_pc.append(pc)
        all_color.append(color)
    pc, color = torch.cat(all_pc), torch.cat(all_color)
    route = dict(color_mean=color.mean(0), color_std=color.std(0).clamp_min(0.05))
    key = normalized_keys(pc, color, route)
    route["normals"], route["thresholds"] = partition(key, a.experts)
    assignment = route_keys(key, route)
    counts = torch.bincount(assignment, minlength=a.experts)
    print("training blocks per expert", counts.tolist(), flush=True)
    if int(counts.min()) < 33:
        raise ValueError(
            "too few training blocks to estimate a 32-dimensional packet subspace"
        )
    all_codes = (on_gpu(c.codes[ids]) - state["mean"]) / state["std"]
    means, proj = [], []
    for k in range(a.experts):
        x = all_codes[assignment == k]
        means.append(x.mean(0))
        x = x - means[-1]
        _, s, v = torch.linalg.svd(x, full_matrices=False)
        proj.append(v[:32].T * math.sqrt(len(x) - 1) / s[:32].clamp_min(0.02))
    route.update(means=torch.stack(means), projection=torch.stack(proj))
    _, _, v = torch.linalg.svd(net.aux.weight.float(), full_matrices=False)
    route["query_projection"] = v[:32].T.contiguous()
    torch.save({k: t.cpu() for k, t in route.items()}, a.out / "route.pt")
    # Training-only indices speed up the spatial shards. Inference recomputes routing.
    np.save(a.out / "training-assignments.npy", assignment.cpu().numpy())


def design(code, shared, local, expert, route, state, net):
    pc = ((code - state["mean"]) / state["std"] - route["means"][expert]) @ route[
        "projection"
    ][expert]
    with torch.autocast("cuda", torch.bfloat16):
        x = net(shared, local, True).float() @ route["query_projection"]
    cond = pc[None, :, None].expand(*x.shape[:-1], 32).clamp(-8, 8)
    return F.pad(torch.cat((cond, x.float()), -1), (0, 1), value=1.0)


def train(a, c, prior, base, state, pixel_basis, net, route, ids):
    positions = np.array_split(np.arange(2304), a.shards)[a.shard]
    p = torch.as_tensor(positions, device="cuda")
    assignment = np.load(a.out / "training-assignments.npy")
    for k in range(a.experts):
        examples = ids[assignment == k]
        cov = torch.zeros(len(p), 65, 65, device="cuda")
        rhs = torch.zeros(len(p), 65, 256, device="cuda")
        for first in range(0, len(examples), 40):
            ii = examples[first : first + 40]
            code, hist, z = base_grid(c, prior, base, ii, positions, p)
            shared, local = descriptors(code, hist, z, p, state, pixel_basis)
            gate = DensePacketReadout.activity(z, hist[..., -256:])[..., None, None]
            x = (design(code, shared, local, k, route, state, net) * gate).flatten(1, 2)
            y = (
                on_gpu(c.grids[ii[:, None], positions[None]]).transpose(0, 1) - z
            ).reshape(len(p), -1, 256)
            cov.baddbmm_(x.transpose(1, 2), x)
            rhs.baddbmm_(x.transpose(1, 2), y)
        fac = factor(cov, rhs, 65, 0.03)
        torch.save(
            dict(first=int(positions[0]), stop=int(positions[-1]) + 1, **fac),
            a.data / f"{a.out.name}-expert-{k}-{a.shard}.pt",
        )
        print("fitted", k, len(examples), flush=True)


def merge(a):
    for k in range(a.experts):
        paths = [a.data / f"{a.out.name}-expert-{k}-{s}.pt" for s in range(a.shards)]
        pieces = [torch.load(p, weights_only=True, mmap=True) for p in paths]
        assert pieces[0]["first"] == 0 and pieces[-1]["stop"] == 2304
        assert all(x["stop"] == y["first"] for x, y in zip(pieces, pieces[1:]))
        tensors = [
            torch.cat([p[t] for p in pieces]) for t in ("energy", "left", "right")
        ]
        for method, budget in BUDGETS.items():
            torch.save(pack(*tensors, budget), a.out / f"{method}-{k}.pt")
        del pieces, tensors
        for p in paths:
            p.unlink()


def score(a, c, prior, base, state, dc, net, route):
    branches = {
        m: [
            VariableRankProjection(
                torch.load(a.out / f"{m}-{k}.pt", weights_only=True)
            ).cuda()
            for k in range(a.experts)
        ]
        for m in BUDGETS
    }
    pixel_basis = F.avg_pool2d(dc.codec.basis, 4).reshape(256, 48)
    rgb_basis = dc.codec.basis.mean((2, 3))

    def predict(code, hist, z, p):
        pc, color = keys(code, hist[SITES, :, -256:].transpose(0, 1), state, rgb_basis)
        assignment = route_keys(normalized_keys(pc, color, route), route)
        shared, local = descriptors(code, hist, z, p, state, pixel_basis)
        gate = DensePacketReadout.activity(z, hist[..., -256:])[..., None]
        outputs = {m: z.clone() for m in BUDGETS}
        for k in assignment.unique().tolist():
            b = torch.where(assignment == k)[0]
            x = design(
                code[b], shared[:, b], local[:, b], k, route, state, net
            ).flatten(1, 2)
            for m, bank in branches.items():
                outputs[m][:, b] += (
                    bank[k](x).reshape(len(p), len(b), 1024) * gate[:, b]
                )
        yield from outputs.items()

    score_dataset(a, c, prior, base, dc, tuple(BUDGETS), predict, measure_temporal=True)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action", choices=("calibrate", "train", "merge", "score", "report")
    )
    for k in ("root", "manifest", "data", "base", "condition", "query", "out"):
        parser.add_argument(k, type=Path)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=3)
    parser.add_argument("--experts", type=int, default=16)
    a = parser.parse_args()
    a.out.mkdir(exist_ok=True)
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    if a.action == "merge":
        merge(a)
        return
    c = Corpus(a.data / "grids")
    if a.action == "report":
        summarize(a.out, c.rows, tuple(BUDGETS))
        return
    ids = c.later({}, False)
    state = torch.load(a.condition, map_location="cuda", weights_only=True)
    net = FrameFeatures().cuda().eval()
    net.load_state_dict(torch.load(a.query, map_location="cuda", weights_only=True))
    dc = DisplayCodec(a.root.parent / "cache/decoder.pt", "cuda")
    if a.action == "calibrate":
        calibrate(a, c, ids, state, dc.codec.basis.mean((2, 3)), net)
        return
    base = load_head(a.base)
    prior = RegionalGrids(a.data / "region", dc, c.rows)
    route = torch.load(a.out / "route.pt", map_location="cuda", weights_only=True)
    if a.action == "train":
        train(
            a,
            c,
            prior,
            base,
            state,
            F.avg_pool2d(dc.codec.basis, 4).reshape(256, 48),
            net,
            route,
            ids,
        )
    else:
        score(a, c, prior, base, state, dc, net, route)


if __name__ == "__main__":
    main()
