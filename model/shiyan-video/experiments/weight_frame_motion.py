"""Keep the full-data frame head fixed in design and vary only the motion weighting in its fit."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from allocate_detail_rank import VariableRankProjection
from dense_packet_readout import DensePacketReadout
from fit_frame_context import FrameFeatures, descriptors, normal_update
from full_dense_readout import base_grid, factor, merge_ranks, score_dataset, summarize
from region_prior_grid import RegionalGrids
from scale_local_projection import Corpus, on_gpu
from score_full_train_projection import load_head
from score_sharp_packet import DisplayCodec

MAX_WEIGHT = {"weight3": 3, "weight32": 32}


def design(code, hist, z, p, state, basis, net):
    shared, local = descriptors(code, hist, z, p, state, basis)
    with torch.autocast("cuda", torch.bfloat16):
        x = net(shared, local, True)
    gate = DensePacketReadout.activity(z, hist[..., -256:])[..., None, None]
    return F.pad(x.float(), (0, 1), value=1.0) * gate


def fit(a, c, prior, base, state, basis, net):
    pos = np.array_split(np.arange(2304), a.shards)[a.shard]
    p = torch.as_tensor(pos, device="cuda")
    cov = {m: torch.zeros(len(p), 257, 257, device="cuda") for m in MAX_WEIGHT}
    rhs = {m: torch.zeros(len(p), 257, 256, device="cuda") for m in MAX_WEIGHT}
    metrics = dict(
        count=0, full_weight=0, baseline_sse=0.0, full_weight_baseline_sse=0.0
    )
    ids = c.later({}, False)
    for start in range(0, len(ids), 32):
        ii = ids[start : start + 32]
        code, hist, z = base_grid(c, prior, base, ii, pos, p)
        x = design(code, hist, z, p, state, basis, net)
        truth = (
            on_gpu(c.grids[ii[:, None], pos[None]])
            .transpose(0, 1)
            .unflatten(-1, (4, 256))
        )
        y = truth - z.unflatten(-1, (4, 256))
        previous = torch.cat((hist[..., -256:].unsqueeze(2), truth[:, :, :-1]), 2)
        # The codec has 256 orthonormal analysis rows over 768 RGB patch values.
        rms = (truth - previous).square().mean(-1).div(3).sqrt()
        activity = ((rms * 255 - 3) / 12).clamp(0, 1)
        metrics["count"] += rms.numel()
        mask = activity == 1
        metrics["full_weight"] += int(mask.sum())
        error = y.square().sum(-1)
        metrics["baseline_sse"] += error.double().sum().item()
        metrics["full_weight_baseline_sse"] += error[mask].double().sum().item()
        for method, maximum in MAX_WEIGHT.items():
            weight = (1 + (maximum - 1) * activity).sqrt().unsqueeze(-1)
            normal_update(cov[method], rhs[method], weight * x, weight * y)
        if start % 4096 == 0:
            print(start, len(ids), flush=True)
    for m in MAX_WEIGHT:
        result = factor(cov[m], rhs[m], 256, 0.03)
        torch.save(
            dict(first=int(pos[0]), stop=int(pos[-1]) + 1, **result),
            a.data / f"{a.out.name}-{m}-{a.shard}.pt",
        )
    (a.out / f"mass-{a.shard}.json").write_text(json.dumps(metrics))
    print("complete", len(ids), flush=True)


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
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    cv2.setNumThreads(1)
    a.out.mkdir(exist_ok=True)
    if a.action == "merge":
        merge_ranks(a, tuple(MAX_WEIGHT))
        return
    c = Corpus(a.data / "grids")
    if a.action == "report":
        summarize(a.out, c.rows, tuple(MAX_WEIGHT))
        return
    dc = DisplayCodec(a.root.parent / "cache/decoder.pt", "cuda")
    state = torch.load(a.condition, map_location="cuda", weights_only=True)
    net = FrameFeatures().cuda().eval()
    net.load_state_dict(torch.load(a.query, map_location="cuda", weights_only=True))
    base = load_head(a.base)
    prior = RegionalGrids(a.data / "region", dc, c.rows)
    basis = F.avg_pool2d(dc.codec.basis, 4).reshape(256, 48)
    if a.action == "train":
        fit(a, c, prior, base, state, basis, net)
        return
    heads = {
        m: VariableRankProjection(
            torch.load(a.out / f"{m}-packed.pt", weights_only=True)
        ).cuda()
        for m in MAX_WEIGHT
    }

    def predict(code, hist, z, pos):
        x = design(code, hist, z, pos, state, basis, net).flatten(1, 2)
        for m, head in heads.items():
            yield m, z + head(x).reshape_as(z)

    score_dataset(
        a, c, prior, base, dc, tuple(MAX_WEIGHT), predict, measure_temporal=True
    )


if __name__ == "__main__":
    main()
