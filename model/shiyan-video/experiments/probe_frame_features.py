"""Measure feature diversity and intervene on local frame cues in a frozen full-training readout."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from allocate_detail_rank import VariableRankProjection
from dense_packet_readout import DensePacketReadout
from fit_frame_context import FrameFeatures, descriptors
from full_dense_readout import base_grid
from pretrain_visual import read_frames
from region_prior_grid import RegionalGrids
from scale_local_projection import Corpus
from score_full_train_projection import load_head
from score_sharp_packet import DisplayCodec


def feature_spectrum(c, prior, base, state, basis, net):
    # Same positions and target blocks for all three feature sets.
    p = np.arange(0, 2304, 11)
    pos = torch.as_tensor(p, device="cuda")
    ids = np.concatenate(
        [
            row["offset"] + np.linspace(1, row["blocks"] - 1, 24, dtype=int)
            for row in c.rows
        ]
    )
    names = ("packet", "shared_context", "frame_context")
    sums = {
        k: torch.zeros(len(p), 256, device="cuda", dtype=torch.float64) for k in names
    }
    grams = {
        k: torch.zeros(len(p), 256, 256, device="cuda", dtype=torch.float64)
        for k in names
    }
    count = torch.zeros(len(p), 1, device="cuda", dtype=torch.float64)
    for batch in np.array_split(ids, 50):
        code, hist, z = base_grid(c, prior, base, batch, p, pos)
        w = DensePacketReadout.activity(z, hist[..., -256:]).square()
        shared, local = descriptors(code, hist, z, pos, state, basis)
        pc = ((code - state["mean"]) / state["std"]) @ state["projection"]
        inputs = {"packet": pc[None, :, None].expand(len(p), -1, 4, -1)}
        with torch.autocast("cuda", torch.bfloat16):
            inputs["shared_context"] = net(shared, local, False)
            inputs["frame_context"] = net(shared, local, True)
        wt = w[:, :, None].expand(-1, -1, 4).flatten(1).double().unsqueeze(-1)
        count += wt.sum(1)
        for key, items in inputs.items():
            x = items.flatten(1, 2).double()
            sums[key] += (wt * x).sum(1)
            grams[key] += x.transpose(1, 2) @ (wt * x)
    result = {}
    for key in names:
        mu = sums[key] / count
        cov = grams[key] / count[..., None] - mu.unsqueeze(2) * mu.unsqueeze(1)
        values = torch.linalg.eigvalsh(cov).clamp_min(0)
        effective = values.sum(1).square() / values.square().sum(1).clamp_min(1e-16)
        varying = values.sum(1) / (values.sum(1) + mu.square().sum(1)).clamp_min(1e-16)
        result[key] = dict(
            median_covariance_participation_rank=float(effective.median()),
            median_variation_fraction=float(varying.median()),
        )
    return dict(blocks=len(ids), sites=len(p), features=result)


def hand_intervention(a, c, prior, base, state, basis, net, head, dc):
    pos = torch.arange(2304, device="cuda")
    sites = np.arange(2304)
    stats = {}
    n = 0
    for i in range(3):
        spec = torch.load(
            a.root.parent / "cache" / f"clip-{i}.pt", mmap=True, weights_only=True
        )["spec"]
        row = c.by_file[spec["file"]]
        start = spec["first_frame"] // 4 + 1
        x, y, r, b = [
            round(v * s) for v, s in zip(spec["relative_box"], (1024, 576, 1024, 576))
        ]
        raw = read_frames(
            a.manifest.parent / row["file"], start * 4, 68, native=True, max_edge=1024
        )
        frames = torch.as_tensor(raw).unflatten(0, (-1, 4)).permute(0, 1, 4, 2, 3)
        for first in range(0, 17, 4):
            gt = frames[first : first + 4].cuda().float()[..., y:b, x:r] / 255
            ids = row["offset"] + start + np.arange(first, first + len(gt))
            code, hist, z = base_grid(c, prior, base, ids, sites, pos)
            shared, local_features = descriptors(code, hist, z, pos, state, basis)
            gate = DensePacketReadout.activity(z, hist[..., -256:])[..., None]
            mask = gt.mean(2).diff(dim=1).abs() >= 5 / 255

            def decode(grid):
                image = dc.decode(
                    grid.transpose(0, 1).reshape(-1, 36, 64, 1024)
                ).reshape(-1, 4, 3, 576, 1024)
                return image[..., y:b, x:r]

            def sum2(v):
                return v[:, 1:].square().mean(2)[mask].double().sum().item()

            coarse = decode(z)
            images = {}
            for key, local in (
                ("actual", local_features),
                ("reverse", local_features.flip(2)),
                (
                    "mean",
                    local_features.mean(2, keepdim=True).expand_as(local_features),
                ),
            ):
                with torch.autocast("cuda", torch.bfloat16):
                    f = net(shared, local, True)
                f = F.pad(f.float(), (0, 1), value=1.0).flatten(1, 2)
                images[key] = decode(z + head(f).reshape_as(z) * gate)
            values = {
                "needed_correction": gt - coarse,
                "actual_correction": images["actual"] - coarse,
                "reverse_local_change": images["reverse"] - images["actual"],
                "mean_local_change": images["mean"] - images["actual"],
                "reverse_target_change": gt.flip(1) - gt,
            }
            for key, v in values.items():
                stats[key] = stats.get(key, 0.0) + sum2(v)
            n += int(mask.sum())
    return dict(pixels=n, rms_u8={k: 255 * (v / n) ** 0.5 for k, v in stats.items()})


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "manifest", "data", "base", "condition", "head", "out"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    torch.set_num_threads(1)
    c = Corpus(a.data / "grids")
    dc = DisplayCodec(a.root.parent / "cache/decoder.pt", "cuda")
    base = load_head(a.base)
    prior = RegionalGrids(a.data / "region", dc, c.rows)
    net = FrameFeatures().cuda().eval()
    net.load_state_dict(torch.load(a.head / "query.pt", weights_only=True))
    state = torch.load(a.condition, weights_only=True, map_location="cuda")
    basis = F.avg_pool2d(dc.codec.basis, 4).reshape(256, 48)
    head = VariableRankProjection(
        torch.load(a.head / "frame-packed.pt", weights_only=True)
    ).cuda()
    result = dict(
        spectrum=feature_spectrum(c, prior, base, state, basis, net),
        interventions=hand_intervention(a, c, prior, base, state, basis, net, head, dc),
    )
    a.out.write_text(json.dumps(result, indent=2))
    print(result, flush=True)


if __name__ == "__main__":
    main()
