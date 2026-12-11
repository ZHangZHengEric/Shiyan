"""Reverse temporal features at successive stages of the trained native-grid readout."""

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
from region_prior_grid import RegionalGrids
from scale_local_projection import Corpus
from score_full_train_projection import load_head
from score_sharp_packet import DisplayCodec


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "data", "base", "state", "head", "out"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    torch.set_num_threads(1)
    dc = DisplayCodec(a.root.parent / "cache/decoder.pt", "cuda")
    c = Corpus(a.data / "grids")
    prior = RegionalGrids(a.data / "region", dc, c.rows)
    base = load_head(a.base)
    state = torch.load(a.state, weights_only=True, map_location="cuda")
    net = FrameFeatures().cuda().eval()
    net.load_state_dict(torch.load(a.head / "query.pt", weights_only=True))
    readout = VariableRankProjection(
        torch.load(a.head / "frame-packed.pt", weights_only=True)
    ).cuda()
    basis = F.avg_pool2d(dc.codec.basis, 4).reshape(256, 48)
    sites = np.arange(2304)
    pos = torch.as_tensor(sites, device="cuda")
    totals = {}
    for i in range(3):
        item = torch.load(
            a.root.parent / "cache" / f"clip-{i}.pt", mmap=True, weights_only=True
        )
        s = item["spec"]
        row = c.by_file[s["file"]]
        x, y, r, b = [
            round(u * n) for u, n in zip(s["relative_box"], (1024, 576, 1024, 576))
        ]
        for k in range(1, 18, 3):
            end = min(k + 3, 18)
            ids = row["offset"] + s["first_frame"] // 4 + np.arange(k, end)
            gt = (
                item["target"][4 * k : 4 * end, :, y:b, x:r]
                .cuda()
                .float()
                .reshape(-1, 4, 3, b - y, r - x)
                / 255
            )
            code, hist, z = base_grid(c, prior, base, ids, sites, pos)
            shared, local = descriptors(code, hist, z, pos, state, basis)
            gate = DensePacketReadout.activity(z, hist[..., -256:])[..., None]
            with torch.autocast("cuda", torch.bfloat16):
                features = net(shared, local, True)
                reversed_input = net(shared, local.flip(2), True)
                app = features[..., :128]
                mid = net.motion[:3](
                    torch.cat(
                        [app, local, net.phase.expand(*local.shape[:-2], 4, 4)], -1
                    )
                )
                reversed_mid = torch.cat([app, net.motion[3:](mid.flip(2))], -1)

            def delta(vec):
                packed = F.pad(vec.float(), (0, 1), value=1).flatten(1, 2)
                return (readout(packed).reshape_as(z) * gate).unflatten(-1, (4, 256))

            base_frames = z.unflatten(-1, (4, 256))
            direct = delta(features)

            def render(grid):
                rgb = dc.decode(
                    grid.reshape(2304, len(ids), 1024)
                    .transpose(0, 1)
                    .reshape(-1, 36, 64, 1024)
                )
                return rgb.reshape(-1, 4, 3, 576, 1024)[..., y:b, x:r]

            original = render(base_frames + direct)
            mask = gt.mean(2).diff(dim=1).abs() >= 5 / 255
            goal = (gt.flip(1) - gt)[:, 1:].permute(0, 1, 3, 4, 2)[mask]
            for name, grid in (
                ("local_input", base_frames + delta(reversed_input)),
                ("motion_hidden", base_frames + delta(reversed_mid)),
                ("last_features", base_frames + delta(features.flip(2))),
                ("output_residual", base_frames + direct.flip(2)),
                ("coarse_only", base_frames.flip(2) + direct),
                ("entire_output", (base_frames + direct).flip(2)),
            ):
                out = render(grid)
                diff = (out - original)[:, 1:].permute(0, 1, 3, 4, 2)[mask]
                sums = np.array(
                    [
                        diff.square().double().sum().item(),
                        (diff * goal).double().sum().item(),
                        goal.square().double().sum().item(),
                        diff.numel(),
                    ]
                )
                totals[name] = totals.get(name, 0) + sums
    result = {}
    for k, (energy, dot, target, n) in totals.items():
        assert n == 536220 * 3
        result[k] = dict(
            rgb_rms_u8=float(255 * np.sqrt(energy / n)),
            true_reverse_rms_u8=float(255 * np.sqrt(target / n)),
            cosine=float(dot / np.sqrt(energy * target)),
        )
    a.out.write_text(json.dumps(result, indent=2))
    print(result, flush=True)


if __name__ == "__main__":
    main()
