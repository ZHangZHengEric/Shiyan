"""Score train-set native-grid reconstructions against the original aligned RGB frames."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from prepare_train_grids import Segments
from scale_local_projection import Corpus, RegionalProjection, build_head, on_gpu
from score_sharp_packet import DisplayCodec


def load_head(file):
    ck = torch.load(file, map_location="cpu", weights_only=True)
    state = ck["model"]
    if "channels" in ck:
        from learn_roi_grid import GridCodec

        head = GridCodec(ck["channels"], state["scale"], ck.get("warp", False))
    else:
        head = build_head(
            ck["mode"],
            (36, 64),
            1,
            96,
            state["code_mean"],
            state["code_scale"],
            state["channel_scale"],
        )
    head.load_state_dict(state)
    return head.cuda().eval()


def edge_measure(x):
    # Per-frame RGB first differences in full-resolution 8-bit channel units.
    dx = F.pad(x[..., 1:] - x[..., :-1], (0, 1))
    dy = F.pad(x[..., 1:, :] - x[..., :-1, :], (0, 0, 0, 1))
    return (dx.abs() + dy.abs()).mean(2) * 255


def sums(target, pred, mask):
    e = pred - target
    sq = e.square().mean(2)
    result = dict(
        sse=sq.sum(dtype=torch.float64),
        motion_sse=(sq[:, 1:] * mask).sum(dtype=torch.float64),
    )
    on = off = 0.0
    for axis in (3, 4):
        tail = [slice(None)] * 5
        tail[axis] = slice(1, None)
        gr = e[:, 1:].diff(dim=axis).abs().mean(2) * 255
        valid = mask[tuple(tail[j] for j in (0, 1, 3, 4))]
        phase = torch.arange(1, e.shape[axis], device=e.device) % 16 == 0
        boundary = phase.reshape((1, 1, -1, 1) if axis == 3 else (1, 1, 1, -1))
        on = on + (gr * valid * boundary).sum(dtype=torch.float64)
        off = off + (gr * valid * ~boundary).sum(dtype=torch.float64)
    result["grid_on_abs"] = on
    result["grid_off_abs"] = off
    peaks = F.max_pool2d(edge_measure(pred[:, 1:]), 8)
    active_tiles = F.max_pool2d(mask.float(), 8).bool()
    result["edge_peak_sum"] = (peaks * active_tiles).sum(dtype=torch.float64)
    return result


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("manifest", "root", "data", "weights", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument(
        "--subset",
        action="store_true",
        help="Score the same 17 target blocks per recording as subset training.",
    )
    a = p.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    a.out.mkdir(exist_ok=True)
    c = Corpus(a.data)
    dc = DisplayCodec(a.root.parent / "cache/decoder.pt", "cuda")
    head = load_head(a.weights)
    from learn_roi_grid import GridCodec, Inputs

    native_input = Inputs(c) if isinstance(head, GridCodec) else None
    prior = None
    if isinstance(head, RegionalProjection):
        from region_prior_grid import RegionalGrids

        prior = RegionalGrids(a.data.parent / "region", dc, c.rows)
    ds = Segments(a.manifest, c.rows, a.shard, a.shards, a.out)
    if a.subset:
        fixed = {}
        for i in range(3):
            spec = torch.load(
                a.root.parent / "cache" / f"clip-{i}.pt", weights_only=True, mmap=True
            )["spec"]
            fixed[spec["file"]] = spec["first_frame"] // 4 + 1
        ids = c.later(fixed, True).reshape(len(c.rows), 17)
        ds.items = [
            (i, row["file"], int(ids[i, 0]) - row["offset"], 17)
            for i, row in enumerate(c.rows)
            if i % a.shards == a.shard and not (a.out / f"record-{i}.json").is_file()
        ]
    loader = DataLoader(
        ds,
        batch_size=None,
        num_workers=a.workers,
        multiprocessing_context="spawn",
        prefetch_factor=1,
    )
    pos = torch.arange(2304, device="cuda")
    for record, start, frames in loader:
        first = int(start > 0)
        row = c.rows[record]
        idx = row["offset"] + start
        gt = (
            frames.unflatten(0, (-1, 4))[1:].permute(0, 1, 4, 2, 3).cuda().float() / 255
        )
        ids = np.arange(idx + 1 - first, idx + 1 - first + len(gt))
        if a.subset or start == 0:
            stats = {}
        for off in range(0, len(ids), 2):
            ii = ids[off : off + 2]
            t = gt[off : off + len(ii)]
            hist = on_gpu(c.grids[ii - 1]).transpose(0, 1)
            code = on_gpu(c.codes[ii])
            stages = []
            if prior is not None:
                delta = prior.read(ii, np.arange(2304), code)
                initial = (
                    hist[..., None, -256:] + delta.unflatten(-1, (4, 256))
                ).flatten(-2)
                stages.append(
                    ("regional", initial.transpose(0, 1).reshape(-1, 36, 64, 1024))
                )
                hist = torch.cat((hist, delta), -1)
            with torch.autocast("cuda", torch.bfloat16):
                if native_input is None:
                    out = (
                        head.grid(hist, pos, head.condition(code))
                        .transpose(0, 1)
                        .reshape(-1, 36, 64, 1024)
                    )
                    wire_values = 2048
                else:
                    packet = native_input.encode(head, ii)
                    wire_values = packet.shape[1]
                    out = head.decode(
                        packet,
                        hist.transpose(0, 1),
                        pos[None].expand(len(ii), -1),
                        dc.codec.basis.sum((1, 2, 3)),
                        hist.transpose(0, 1)[..., -256:],
                        dc.codec.basis,
                    ).reshape(-1, 36, 64, 1024)
            z = on_gpu(c.grids[ii]).reshape_as(out)
            mask = t.mean(2).diff(dim=1).abs() >= 5 / 255
            tiles = F.max_pool2d(mask.float(), 8).bool()
            total_edges = mask[:, :, 1:, :].sum() + mask[:, :, :, 1:].sum()
            edge_count = mask[:, :, 16::16, :].sum() + mask[:, :, :, 16::16].sum()
            additions = dict(
                blocks=len(ii),
                transmitted_bytes=len(ii) * 2 * wire_values,
                pixels=t.numel() // 3,
                motion_pixels=mask.sum(),
                boundary_edges=edge_count,
                away_edges=total_edges - edge_count,
                tiles=tiles.sum(),
                real_edge_peak_sum=(
                    F.max_pool2d(edge_measure(t[:, 1:]), 8) * tiles
                ).sum(dtype=torch.float64),
            )
            for name, grid in [*stages, ("model", out), ("codec", z)]:
                im = dc.decode(grid).reshape_as(t)
                for key, val in sums(t, im, mask).items():
                    additions[name + "_" + key] = val
            for key, val in additions.items():
                stats[key] = stats.get(key, 0) + val
        if a.subset or ids[-1] + 1 == row["offset"] + row["blocks"]:
            report = {
                k: (v.item() if torch.is_tensor(v) else v) for k, v in stats.items()
            }
            assert report["blocks"] == (17 if a.subset else row["blocks"] - 1)
            (a.out / f"record-{record}.json").write_text(
                json.dumps(dict(file=row["file"], **report))
            )
            print(record, report["blocks"], flush=True)


if __name__ == "__main__":
    main()
