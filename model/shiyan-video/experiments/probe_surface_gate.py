"""Check what the two trained surface paths draw and which one the visual head selects."""

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from full_dense_readout import base_grid
from native_transport import NativeHead, rgb
from region_prior_grid import RegionalGrids
from scale_local_projection import Corpus
from score_full_train_projection import load_head
from score_sharp_packet import DisplayCodec


def display(dc, z, coarse, candidate):
    delta = F.conv2d((candidate - coarse).flatten(0, 1), dc.codec.basis, stride=16)
    grid = delta.reshape_as(z.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
    return dc.decode(z + grid.float()).reshape_as(coarse)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "cache", "base", "state", "experiment"):
        parser.add_argument(key, type=Path)
    parser.add_argument("methods", nargs="+")
    a = parser.parse_args()
    torch.set_num_threads(1)
    dc = DisplayCodec(a.root.parent / "cache/decoder.pt", "cuda")
    c = Corpus(a.cache / "grids")
    prior = RegionalGrids(a.cache / "region", dc, c.rows)
    base = load_head(a.base)
    state = torch.load(a.state, map_location="cuda", weights_only=True)
    sites = np.arange(2304)
    pos = torch.as_tensor(sites, device="cuda")
    with (a.experiment / "gate.tsv").open("w", newline="") as stream:
        table = csv.writer(stream, delimiter="\t", lineterminator="\n")
        table.writerow(
            (
                "method",
                "clip",
                "moving_pixels",
                "static_pixels",
                "copy_gate_moving",
                "copy_gate_static",
                "oracle_copy_moving",
                "gate_oracle_agree_moving",
                "selected_db",
                "copy_db",
                "synth_db",
                "oracle_db",
                "repeat_history_db",
            )
        )
        for method in a.methods:
            net = NativeHead(method.rsplit("-", 1)[0]).cuda().eval()
            net.load_state_dict(
                torch.load(a.experiment / f"{method}.pt", weights_only=True)
            )
            n_total = sse_total = 0
            for i in range(3):
                item = torch.load(
                    a.root.parent / "cache" / f"clip-{i}.pt",
                    mmap=True,
                    weights_only=True,
                )
                spec = item["spec"]
                row = c.by_file[spec["file"]]
                x, y, r, b = (
                    round(f * n)
                    for f, n in zip(spec["relative_box"], (1024, 576, 1024, 576))
                )
                counts = np.zeros(6, np.int64)
                sse = np.zeros(5)
                for j in range(1, 18):
                    ids = np.array([row["offset"] + spec["first_frame"] // 4 + j])
                    gt = item["target"][4 * j : 4 * j + 4].cuda().float()[None] / 255
                    packet, hist, z = base_grid(c, prior, base, ids, sites, pos)
                    h = hist.transpose(0, 1).reshape(1, 36, 64, 1024)
                    z = z.transpose(0, 1).reshape_as(h)
                    with torch.autocast("cuda", torch.bfloat16):
                        earlier, coarse = rgb(dc, h), rgb(dc, z)
                        delta, (logits, copy, synth) = net(
                            earlier,
                            coarse,
                            packet,
                            packet.new_zeros(1, 2),
                            state,
                            return_candidates=True,
                        )
                        # Use the original delta for the factual path, preserving BF16 rounding.
                        dg = F.conv2d(delta.flatten(0, 1), dc.codec.basis, stride=16)
                        dz = dg.reshape(1, 1024, 36, 64).permute(0, 2, 3, 1).float()
                        actual = dc.decode(z + dz).reshape_as(coarse)
                        copied = display(dc, z, coarse, copy)
                        drawn = display(dc, z, coarse, synth)
                        repeated = dc.decode(h)[-1:].expand(4, -1, -1, -1)[None]
                    difference = ((copied - gt).abs() - (drawn - gt).abs()).mean(2)
                    oracle = F.avg_pool2d(difference, 7, stride=1, padding=3) <= 0
                    mask = gt.mean(2).diff(dim=1).abs()[0, :, y:b, x:r] >= 5 / 255
                    hard = logits[0, 1:, 0, y:b, x:r] >= 0
                    best = oracle[0, 1:, y:b, x:r]
                    counts += [
                        mask.sum().item(),
                        (~mask).sum().item(),
                        hard[mask].sum().item(),
                        hard[~mask].sum().item(),
                        best[mask].sum().item(),
                        (hard[mask] == best[mask]).sum().item(),
                    ]
                    for k, out in enumerate(
                        (
                            actual,
                            copied,
                            drawn,
                            torch.where(oracle[:, :, None], copied, drawn),
                            repeated,
                        )
                    ):
                        sse[k] += (
                            (out - gt)
                            .square()
                            .mean(2)[0, 1:, y:b, x:r][mask]
                            .double()
                            .sum()
                            .item()
                        )
                table.writerow(
                    [
                        method,
                        i,
                        *counts[:2],
                        *(counts[2:] / counts[[0, 1, 0, 0]]),
                        *(-10 * np.log10(sse / counts[0])),
                    ]
                )
                n_total += counts[0]
                sse_total += sse[0]
            expected = json.loads(
                (
                    a.experiment / "eval-3072" / (method.rsplit("-", 1)[0] + ".json")
                ).read_text()
            )[method]["hand"]
            if (
                n_total != 536220
                or abs(-10 * math.log10(sse_total / n_total) - expected) > 0.03
            ):
                raise ValueError(
                    f"surface replay disagrees with full-frame evaluation for {method}"
                )


if __name__ == "__main__":
    main()
