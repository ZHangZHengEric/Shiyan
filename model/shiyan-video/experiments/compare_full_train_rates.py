"""Score several packet decoders with a single aligned pass over the original training video."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from learn_roi_grid import GridCodec, Inputs
from prepare_train_grids import Segments
from region_prior_grid import RegionalGrids
from scale_local_projection import Corpus, RegionalProjection, on_gpu
from score_full_train_projection import edge_measure, load_head, sums
from score_sharp_packet import DisplayCodec


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("manifest", "root", "data", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("weights", nargs="+", type=Path)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    a = p.parse_args()
    a.out.mkdir(exist_ok=True)
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    c = Corpus(a.data)
    inputs = Inputs(c)
    dc = DisplayCodec(a.root.parent / "cache/decoder.pt", "cuda")
    bias = dc.codec.basis.sum((1, 2, 3))
    models = {file.parent.name: load_head(file) for file in a.weights}
    if len(models) != len(a.weights):
        p.error("each weight file needs a distinct experiment directory name")
    prior = (
        RegionalGrids(a.data.parent / "region", dc, c.rows)
        if any(isinstance(model, RegionalProjection) for model in models.values())
        else None
    )
    ds = Segments(a.manifest, c.rows, a.shard, a.shards, a.out)
    loader = torch.utils.data.DataLoader(
        ds,
        batch_size=None,
        num_workers=2,
        multiprocessing_context="spawn",
        prefetch_factor=1,
    )
    pos = torch.arange(2304, device="cuda")[None]
    for record, start, frames in loader:
        row = c.rows[record]
        idx = row["offset"] + start
        gt = (
            frames.unflatten(0, (-1, 4))[1:].permute(0, 1, 4, 2, 3).cuda().float() / 255
        )
        ids = np.arange(idx + int(start == 0), idx + int(start == 0) + len(gt))
        if start == 0:
            stats = {}
        for j in range(0, len(ids), 2):
            ii = ids[j : j + 2]
            t = gt[j : j + len(ii)]
            hist = on_gpu(c.grids[ii - 1])
            if prior is not None:
                code = on_gpu(c.codes[ii])
                regional_hist = torch.cat(
                    (hist.transpose(0, 1), prior.read(ii, np.arange(2304), code)), -1
                )
            z = on_gpu(c.grids[ii]).reshape(-1, 36, 64, 1024)
            m = t.mean(2).diff(dim=1).abs() >= 5 / 255
            tiles = F.max_pool2d(m.float(), 8).bool()
            nedge = m[:, :, 1:, :].sum() + m[:, :, :, 1:].sum()
            on = m[:, :, 16::16, :].sum() + m[:, :, :, 16::16].sum()
            additions = dict(
                blocks=len(ii),
                pixels=t.numel() // 3,
                motion_pixels=m.sum(),
                tiles=tiles.sum(),
                boundary_edges=on,
                away_edges=nedge - on,
                real_edge_peak_sum=(
                    F.max_pool2d(edge_measure(t[:, 1:]), 8) * tiles
                ).sum(dtype=torch.float64),
            )
            for name in ["codec", *models]:
                if name == "codec":
                    grid = z
                else:
                    model = models[name]
                    with torch.autocast("cuda", torch.bfloat16):
                        if isinstance(model, GridCodec):
                            packet = inputs.encode(model, ii)
                            grid = model.decode(
                                packet,
                                hist,
                                pos.expand(len(ii), -1),
                                bias,
                                hist[..., -256:],
                                dc.codec.basis,
                            ).reshape_as(z)
                            additions[name + "_bytes"] = (
                                packet.numel() * packet.element_size()
                            )
                        elif isinstance(model, RegionalProjection):
                            grid = (
                                model.grid(regional_hist, pos[0], model.condition(code))
                                .transpose(0, 1)
                                .reshape_as(z)
                            )
                            additions[name + "_bytes"] = c.codes[ii].nbytes
                        else:
                            raise ValueError(f"unsupported head in {name}")
                im = dc.decode(grid).reshape_as(t)
                for k, v in sums(t, im, m).items():
                    additions[name + "_" + k] = v
            for k, v in additions.items():
                stats[k] = stats.get(k, 0) + v
        if ids[-1] + 1 == row["offset"] + row["blocks"]:
            result = {
                k: (v.item() if torch.is_tensor(v) else v) for k, v in stats.items()
            }
            assert result["blocks"] == row["blocks"] - 1
            (a.out / f"record-{record}.json").write_text(
                json.dumps(dict(file=row["file"], **result))
            )
            print(record, result["blocks"], flush=True)


if __name__ == "__main__":
    main()
