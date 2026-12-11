"""Evaluate native visual refinements on unchanged RGB, real history and observed packet."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from full_dense_readout import base_grid, score_dataset, summarize
from native_transport import NativeHead, apply_head
from region_prior_grid import RegionalGrids
from scale_local_projection import Corpus, on_gpu
from score_full_train_projection import load_head
from score_sharp_packet import DisplayCodec


def predict(net, dc, hist, z, code, state):
    h = hist.transpose(0, 1).reshape(-1, 36, 64, 1024)
    coarse = z.transpose(0, 1).reshape_as(h)
    origin = code.new_zeros(len(code), 2)
    with torch.autocast("cuda", torch.bfloat16):
        out = apply_head(net, dc, h, coarse, code, origin, state)
    return out.flatten(1, 2).transpose(0, 1)


def hand_clips(a, c, prior, base, state, dc, models):
    a.out.mkdir(exist_ok=True)
    sites = np.arange(2304)
    pos = torch.as_tensor(sites, device="cuda")
    sums = {}
    for i in range(3):
        item = torch.load(
            a.root.parent / "cache" / f"clip-{i}.pt", weights_only=True, mmap=True
        )
        s = item["spec"]
        row = c.by_file[s["file"]]
        x, y, r, b = [
            round(v * w) for v, w in zip(s["relative_box"], (1024, 576, 1024, 576))
        ]
        frames = {}
        for j in range(1, 18, 2):
            end = min(18, j + 2)
            gt = (
                item["target"][4 * j : 4 * end]
                .cuda()
                .float()
                .reshape(-1, 4, 3, 576, 1024)
                / 255
            )
            ids = row["offset"] + s["first_frame"] // 4 + np.arange(j, end)
            code, hist, z = base_grid(c, prior, base, ids, sites, pos)
            mask = gt.mean(2).diff(dim=1).abs() >= 5 / 255
            hand = mask[..., y:b, x:r]
            grids = dict(initial=z, codec=on_gpu(c.grids[ids]).transpose(0, 1))
            for k, net in models.items():
                grids[k] = predict(net, dc, hist, z, code, state)
            for k, g in grids.items():
                out = dc.decode(g.transpose(0, 1).reshape(-1, 36, 64, 1024)).reshape_as(
                    gt
                )
                diff = (out - gt).square().mean(2)
                t = sums.setdefault(k, {})
                for key, v in (
                    ("hand", diff[:, 1:, ..., y:b, x:r][hand]),
                    ("motion", diff[:, 1:][mask]),
                    ("static", diff[:, 1:][~mask]),
                    ("full", diff),
                ):
                    t[key + "_n"] = t.get(key + "_n", 0) + v.numel()
                    t[key + "_sse"] = t.get(key + "_sse", 0) + v.double().sum().item()
                change = out.diff(dim=1)[..., y:b, x:r].permute(0, 1, 3, 4, 2)[hand]
                true = gt.diff(dim=1)[..., y:b, x:r].permute(0, 1, 3, 4, 2)[hand]
                for key, v in (
                    ("energy", change.square()),
                    ("dot", change * true),
                    ("truth", true.square()),
                ):
                    t[key] = t.get(key, 0) + v.double().sum().item()
                patch = out[..., y:b, x:r].flatten(0, 1).permute(0, 2, 3, 1)
                frames.setdefault(k, []).append(
                    patch.mul(255).round().byte().cpu().numpy()
                )
        for k in models:
            p = a.out / k
            p.mkdir(exist_ok=True)
            np.savez_compressed(
                p / f"clip-{i}.npz",
                original=item["target"][4:, :, y:b, x:r].permute(0, 2, 3, 1).numpy(),
                frames=np.concatenate(frames[k]),
                initial=np.concatenate(frames["initial"]),
                codec=np.concatenate(frames["codec"]),
            )
    result = {}
    for k, s in sums.items():
        assert s["hand_n"] == 536220
        result[k] = {
            m: 10 * math.log10(s[m + "_n"] / s[m + "_sse"])
            for m in ("hand", "motion", "static", "full")
        }
        result[k].update(
            change_ratio=math.sqrt(s["energy"] / s["truth"]),
            change_cosine=s["dot"] / math.sqrt(s["energy"] * s["truth"]),
        )
    (a.out / "hand.json").write_text(json.dumps(result, indent=2))
    print(result, flush=True)


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("hands", "all", "report"))
    for k in ("root", "manifest", "data", "base", "state", "checkpoints", "out"):
        p.add_argument(k, type=Path)
    p.add_argument(
        "--models",
        nargs="+",
        required=True,
        help="Mode and checkpoint name, for example transport-3072",
    )
    p.add_argument("--shard", type=int, default=0)
    p.add_argument(
        "--weights",
        nargs="*",
        default=[],
        metavar="NAME=PATH",
        help="Score separately trained weights together. The checkpoint basename identifies its architecture.",
    )
    p.add_argument("--shards", type=int, default=3)
    a = p.parse_args()
    sources = {}
    for entry in a.weights:
        name, sep, path = entry.partition("=")
        if not sep or not path or name not in a.models or name in sources:
            p.error(f"invalid --weights binding: {entry}")
        sources[name] = Path(path)
    torch.set_num_threads(1)
    a.out.mkdir(exist_ok=True)
    c = Corpus(a.data / "grids")
    if a.action == "report":
        summarize(a.out, c.rows, a.models)
        return
    dc = DisplayCodec(a.root.parent / "cache/decoder.pt", "cuda")
    prior = RegionalGrids(a.data / "region", dc, c.rows)
    base = load_head(a.base)
    state = torch.load(a.state, weights_only=True, map_location="cuda")
    models = {}
    for k in a.models:
        path = sources.get(k, a.checkpoints / (k + ".pt"))
        mode = path.stem.rsplit("-", 1)[0]
        net = NativeHead(mode).cuda().eval()
        net.load_state_dict(torch.load(path, weights_only=True))
        models[k] = net
    if a.action == "hands":
        hand_clips(a, c, prior, base, state, dc, models)
    else:

        def grids(code, hist, z, pos):
            for k, net in models.items():
                yield k, predict(net, dc, hist, z, code, state)

        score_dataset(a, c, prior, base, dc, a.models, grids, measure_temporal=True)


if __name__ == "__main__":
    main()
