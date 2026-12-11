"""Time one full-frame native visual readout and its decoded RGB output on real inputs."""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from full_dense_readout import base_grid
from native_transport import NativeHead, apply_head
from region_prior_grid import RegionalGrids
from scale_local_projection import Corpus
from score_full_train_projection import load_head
from score_sharp_packet import DisplayCodec


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "cache", "base", "state", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("checkpoints", nargs="+", type=Path)
    a = p.parse_args()
    torch.set_num_threads(1)
    dc = DisplayCodec(a.root.parent / "cache/decoder.pt", "cuda")
    c = Corpus(a.cache / "grids")
    prior = RegionalGrids(a.cache / "region", dc, c.rows)
    base = load_head(a.base)
    state = torch.load(a.state, map_location="cuda", weights_only=True)
    sites = np.arange(2304)
    pos = torch.as_tensor(sites, device="cuda")
    blocks = []
    for i in range(3):
        spec = torch.load(
            a.root.parent / "cache" / f"clip-{i}.pt", weights_only=True, mmap=True
        )["spec"]
        row = c.by_file[spec["file"]]
        for j in (1, 6, 12):
            packet, h, z = base_grid(
                c,
                prior,
                base,
                np.array([row["offset"] + spec["first_frame"] // 4 + j]),
                sites,
                pos,
            )
            blocks.append(
                (
                    packet,
                    h.transpose(0, 1).reshape(1, 36, 64, 1024),
                    z.transpose(0, 1).reshape(1, 36, 64, 1024),
                )
            )
    origin = pos.new_zeros(1, 2, dtype=torch.float32)
    methods = []
    for path in a.checkpoints:
        name = path.stem.rsplit("-", 1)[0]
        net = NativeHead(name).cuda().eval()
        net.load_state_dict(torch.load(path, weights_only=True, map_location="cuda"))
        methods.append((name, net, []))
    rng = np.random.default_rng(17051)
    for iteration in range(81):
        packet, h, z = blocks[iteration % len(blocks)]
        for index in rng.permutation(len(methods)):
            name, net, measurements = methods[index]
            start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            start.record()
            with torch.autocast("cuda", torch.bfloat16):
                dc.decode(apply_head(net, dc, h, z, packet, origin, state))
            end.record()
            if iteration >= 18:
                measurements.append((start, end))
    torch.cuda.synchronize()
    with a.out.open("w", newline="") as stream:
        table = csv.writer(stream, delimiter="\t", lineterminator="\n")
        table.writerow(("method", "device", "blocks", "ms_p50", "ms_p90"))
        for name, _, pairs in methods:
            times = [a.elapsed_time(b) for a, b in pairs]
            table.writerow(
                [
                    name,
                    torch.cuda.get_device_name(),
                    len(times),
                    *np.percentile(times, [50, 90]),
                ]
            )


if __name__ == "__main__":
    main()
