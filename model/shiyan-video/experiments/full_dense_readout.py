"""Fit compact native-grid readouts on every training block and score decoded original frames."""

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from allocate_detail_rank import directions, pack, VariableRankProjection
from dense_packet_readout import DensePacketReadout
from prepare_train_grids import Segments
from region_prior_grid import RegionalGrids
from scale_local_projection import Corpus, on_gpu
from score_full_train_projection import load_head
from score_sharp_packet import DisplayCodec, rgba


METHODS = ("global", "local")


def packet_stats(corpus, ids, dimensions):
    code = on_gpu(corpus.codes[ids])
    mean, std = code.mean(0), code.std(0).clamp_min(0.01)
    x = (code - mean) / std
    covariance = x.T @ x / (len(ids) - 1)
    eigen, v = torch.linalg.eigh(covariance)
    projection = (
        v[:, -dimensions:].flip(1) / eigen[-dimensions:].flip(0).clamp_min(1e-5).sqrt()
    )
    rng = torch.Generator(device="cpu").manual_seed(781)
    # Local fields use a fixed random Fourier map. The regression output is learned on real encoder targets.
    fourier = torch.randn(8 * 25 + 32 + 32 + 4, dimensions // 2, generator=rng).cuda()
    phase = torch.rand(dimensions // 2, generator=rng).cuda() * (2 * math.pi)
    project_history = torch.randn(256, 32, generator=rng).cuda() / 16
    project_hint = torch.randn(1024, 32, generator=rng).cuda() / 32
    return dict(
        mean=mean,
        std=std,
        projection=projection,
        fourier=fourier / math.sqrt(fourier.shape[0]),
        phase=phase,
        project_history=project_history,
        project_hint=project_hint,
    )


def conditions(code, history, z, positions, state):
    # z, history and output features use cells x blocks x channels throughout.
    clean = (code - state["mean"]) / state["std"]
    shared = clean @ state["projection"]
    yield "global", F.pad(shared, (0, 1), value=1)[None].expand(len(positions), -1, -1)
    box = code[:, :4] * 8
    xy = (torch.stack((positions % 64, positions // 64), -1).float() + 0.5) * 16
    uv = (xy[None] - box[:, None, :2]) / (
        box[:, None, 2:] - box[:, None, :2]
    ).clamp_min(1)
    field = clean[:, 8:].reshape(-1, 8, 15, 17)
    patches = F.unfold(field, 5, padding=2).reshape(len(code), 200, 15, 17)
    local = F.grid_sample(
        patches, (2 * uv - 1)[:, :, None], align_corners=False, padding_mode="border"
    )[:, :, :, 0].permute(2, 0, 1)
    previous = history[..., -256:]
    delta = (z.unflatten(-1, (4, 256)) - previous.unsqueeze(-2)).flatten(-2)
    native = F.layer_norm(previous, (256,)) @ state["project_history"]
    movement = F.layer_norm(delta, (1024,)) @ state["project_hint"]
    phase = (uv * uv.new_tensor([17, 15])).remainder(1) - 0.5
    xy_features = torch.cat((uv.clamp(-1, 2), phase), -1).transpose(0, 1)
    feature = torch.cat((local.clamp(-5, 5), native, movement, xy_features), -1)
    nonlinear = (feature @ state["fourier"] + state["phase"]).cos() * math.sqrt(2)
    half = shared.shape[-1] // 2
    yield (
        "local",
        F.pad(
            torch.cat(
                (shared[None, :, :half].expand(len(positions), -1, -1), nonlinear), -1
            ),
            (0, 1),
            value=1,
        ),
    )


def base_grid(corpus, regional, head, ids, positions, pos):
    history = on_gpu(corpus.grids[ids[:, None] - 1, positions[None]]).transpose(0, 1)
    code = on_gpu(corpus.codes[ids])
    prior = regional.read(ids, positions, code)
    with torch.autocast("cuda", torch.bfloat16):
        z = head.grid(
            torch.cat((history, prior), -1), pos, head.condition(code)
        ).float()
    return code, history, z


def factor(covariance, cross, rank, ridge):
    data = {"energy": [], "left": [], "right": []}
    for cov, rhs in zip(covariance.split(16), cross.split(16)):
        energy, left, right = directions(cov, rhs, rank, ridge)
        data["energy"].append(energy.cpu())
        data["left"].append(left.half().cpu())
        data["right"].append(right.half().cpu())
    return {key: torch.cat(v) for key, v in data.items()}


def merge_ranks(a, methods=METHODS):
    for key in methods:
        paths = [a.data / f"{a.out.name}-{key}-{i}.pt" for i in range(a.shards)]
        parts = [torch.load(f, weights_only=True, mmap=True) for f in paths]
        assert parts[0]["first"] == 0 and parts[-1]["stop"] == 2304
        assert all(x["stop"] == y["first"] for x, y in zip(parts, parts[1:]))
        packed = pack(
            *(
                torch.cat([part[k] for part in parts])
                for k in ("energy", "left", "right")
            ),
            a.rank,
        )
        torch.save(packed, a.out / f"{key}-packed.pt")
        ranks = packed["ranks"]
        print(
            key,
            "ranks",
            int(ranks.min()),
            int(ranks.median()),
            int(ranks.max()),
            int(ranks.sum()),
            flush=True,
        )
        del parts, packed
        for f in paths:
            f.unlink()


def train(a, c, prior, base, state, ids):
    positions = np.array_split(np.arange(2304), a.shards)[a.shard]
    pos = torch.as_tensor(positions, device="cuda")
    width = state["projection"].shape[1] + 1
    cov = {k: torch.zeros(len(pos), width, width, device="cuda") for k in METHODS}
    xy = {k: torch.zeros(len(pos), width, 1024, device="cuda") for k in METHODS}
    if a.shard == 0:
        import swanlab

        swanlab.init(
            project="shiyan-video",
            name=f"dense-readout-{a.out.name}-fit",
            mode="online",
            on_online_error="raise",
            config=dict(
                blocks=len(ids),
                feature_width=a.features,
                rank=a.rank,
                ridge=a.ridge,
                methods=METHODS,
                solver="regularized reduced-rank regression",
            ),
        )
    for offset in range(0, len(ids), 48):
        ii = ids[offset : offset + 48]
        code, hist, z = base_grid(c, prior, base, ii, positions, pos)
        gate = DensePacketReadout.activity(z, hist[..., -256:])[..., None]
        residual = on_gpu(c.grids[ii[:, None], positions[None]]).transpose(0, 1) - z
        for key, features in conditions(code, hist, z, pos, state):
            x = features * gate
            cov[key].baddbmm_(x.transpose(1, 2), x)
            xy[key].baddbmm_(x.transpose(1, 2), residual)
        if offset % (48 * 64) == 0:
            print("fitted", offset, "/", len(ids), flush=True)
            if a.shard == 0:
                swanlab.log(
                    {
                        "fit/blocks_seen": offset + len(ii),
                        "fit/fraction": (offset + len(ii)) / len(ids),
                    },
                    step=offset // 48 + 1,
                )
    for key in METHODS:
        rank = min(4 * a.rank, width) if a.adaptive else a.rank
        result = factor(cov[key], xy[key], rank, a.ridge)
        folder, name = (a.data, f"{a.out.name}-{key}") if a.adaptive else (a.out, key)
        if not a.adaptive:
            del result["energy"]
        torch.save(
            dict(first=int(positions[0]), stop=int(positions[-1]) + 1, **result),
            folder / f"{name}-{a.shard}.pt",
        )
    print("fitted all", len(ids), flush=True)
    if a.shard == 0:
        swanlab.log(
            {"fit/blocks_seen": len(ids), "fit/fraction": 1.0},
            step=math.ceil(len(ids) / 48) + 1,
        )
        swanlab.finish()


def read_matrices(out, method, shards):
    saved = [
        torch.load(out / f"{method}-{j}.pt", weights_only=True) for j in range(shards)
    ]
    assert saved[0]["first"] == 0 and saved[-1]["stop"] == 2304
    assert all(x["stop"] == y["first"] for x, y in zip(saved, saved[1:]))
    return tuple(torch.cat([x[k] for x in saved]).cuda() for k in ("left", "right"))


def write_panels(captures, output, methods=METHODS):
    for i, sequence in captures.items():
        assert len(sequence) == 17
        ordered = [sequence[j] for j in range(17)]
        for key in methods:
            out = output / key
            out.mkdir(exist_ok=True)
            np.savez_compressed(
                out / f"clip-{i}.npz",
                **{
                    dest: np.concatenate([o[src] for o in ordered])
                    for dest, src in [
                        ("frames", key),
                        ("initial", "initial"),
                        ("original", "original"),
                        ("codec", "codec"),
                    ]
                },
            )


def score(a, c, prior, base, state, dc):
    if a.adaptive:
        matrices = {
            k: VariableRankProjection(
                torch.load(a.out / f"{k}-packed.pt", weights_only=True)
            ).cuda()
            for k in METHODS
        }
    else:
        matrices = {k: read_matrices(a.out, k, a.shards) for k in METHODS}

    def predict(code, hist, z, pos):
        gate = DensePacketReadout.activity(z, hist[..., -256:])[..., None]
        for key, features in conditions(code, hist, z, pos, state):
            if a.adaptive:
                delta = matrices[key](features)
            else:
                to_coefficients, to_grid = matrices[key]
                delta = (features @ to_coefficients.float()) @ to_grid.float()
            yield key, z + delta * gate

    score_dataset(a, c, prior, base, dc, METHODS, predict)


def score_dataset(a, c, prior, base, dc, methods, predict, measure_temporal=False):
    datadir = a.out / "scores"
    datadir.mkdir(exist_ok=True)
    ds = Segments(a.manifest, c.rows, a.shard, a.shards, datadir)
    dl = DataLoader(
        ds,
        batch_size=None,
        num_workers=2,
        prefetch_factor=1,
        multiprocessing_context="spawn",
    )
    panels = {}
    for i in range(3):
        s = torch.load(
            a.root.parent / "cache" / f"clip-{i}.pt", mmap=True, weights_only=True
        )["spec"]
        start = c.by_file[s["file"]]["offset"] + s["first_frame"] // 4 + 1
        box = tuple(
            round(v * n) for v, n in zip(s["relative_box"], (1024, 576, 1024, 576))
        )
        panels.update({start + j: (i, j, box) for j in range(17)})
    captures = {}
    positions = np.arange(2304)
    pos = torch.as_tensor(positions, device="cuda")
    for record, start, raw in dl:
        row = c.rows[record]
        if start == 0:
            stats = dict(blocks=0, pixels=0, moving=0)
        first = int(start > 0)
        rgb = raw.unflatten(0, (-1, 4))[1:].permute(0, 1, 4, 2, 3)
        begin = row["offset"] + start + 1 - first
        for off in range(0, len(rgb), 4):
            target = rgb[off : off + 4].cuda().float() / 255
            ids = np.arange(begin + off, begin + off + len(target))
            code, hist, z = base_grid(c, prior, base, ids, positions, pos)
            grids = dict(initial=z, codec=on_gpu(c.grids[ids]).transpose(0, 1))
            grids.update(predict(code, hist, z, pos))
            mask = target.mean(2).diff(dim=1).abs() >= 5 / 255
            if measure_temporal:
                gt_change = target.diff(dim=1).permute(0, 1, 3, 4, 2)[mask]
                energy = gt_change.square().sum(dtype=torch.float64).item()
                stats["target_change_power"] = (
                    stats.get("target_change_power", 0) + energy
                )
            stats["blocks"] += len(ids)
            stats["pixels"] += target.numel() // 3
            stats["moving"] += int(mask.sum())
            for key, grid in grids.items():
                decoded = dc.decode(
                    grid.transpose(0, 1).reshape(-1, 36, 64, 1024)
                ).reshape_as(target)
                if measure_temporal:
                    change = decoded.diff(dim=1).permute(0, 1, 3, 4, 2)[mask]
                    for field, value in (
                        ("change_power", change.square()),
                        ("change_dot", change * gt_change),
                    ):
                        tag = f"{key}_{field}"
                        stats[tag] = (
                            stats.get(tag, 0) + value.sum(dtype=torch.float64).item()
                        )
                sq = (decoded - target).square().mean(2)
                for suffix, val in [("full", sq), ("motion", sq[:, 1:][mask])]:
                    metric = key + "_" + suffix
                    stats[metric] = (
                        stats.get(metric, 0.0) + val.sum(dtype=torch.float64).item()
                    )
                for j, k in enumerate(ids):
                    if k not in panels:
                        continue
                    i, n, (x, y, r, b) = panels[k]
                    entry = captures.setdefault(i, {}).setdefault(n, {})
                    entry[key] = rgba(decoded[j, :, :, y:b, x:r])
                    if key == "initial":
                        entry["original"] = rgba(target[j, :, :, y:b, x:r])
                        stats["hand_n"] = stats.get("hand_n", 0) + int(
                            mask[j, :, y:b, x:r].sum()
                        )
                    name = key + "_hand"
                    stats[name] = (
                        stats.get(name, 0)
                        + sq[j, 1:, y:b, x:r][mask[j, :, y:b, x:r]]
                        .double()
                        .sum()
                        .item()
                    )
        if start + len(rgb) + (1 - first) == row["blocks"]:
            assert stats["blocks"] == row["blocks"] - 1
            write_panels(captures, a.out, methods)
            captures.clear()
            done = datadir / f"record-{record}.json"
            temp = done.with_suffix(".tmp")
            temp.write_text(json.dumps(dict(file=row["file"], **stats)))
            temp.replace(done)
            print("scored", record, stats["blocks"], flush=True)


def summarize(out, rows, methods=METHODS):
    import swanlab

    totals = {}
    by_file = []
    for i, row in enumerate(rows):
        result = json.loads((out / "scores" / f"record-{i}.json").read_text())
        if result["blocks"] != row["blocks"] - 1 or result["file"] != row["file"]:
            raise ValueError(f"source mismatch in training recording {i}")
        by_file.append(result)
        for key, value in result.items():
            if key != "file":
                totals[key] = totals.get(key, 0) + value
    scores = {}
    for k in ("initial", "codec", *methods):
        scores[k] = {
            suffix: 10 * math.log10(totals[count] / totals[k + "_" + suffix])
            for suffix, count in [
                ("motion", "moving"),
                ("full", "pixels"),
                ("hand", "hand_n"),
            ]
        }
    swanlab.init(
        project="shiyan-video",
        name=f"dense-native-{out.name}-training-reconstruction",
        mode="online",
        on_online_error="raise",
        config=dict(training_blocks=totals["blocks"], recordings=len(rows)),
    )
    for i, result in enumerate(by_file):
        swanlab.log(
            {
                f"record/{k}_motion_db": 10
                * math.log10(result["moving"] / result[k + "_motion"])
                for k in ("initial", "codec", *methods)
            },
            step=i + 1,
        )
    swanlab.log(
        {f"train/{k}_{m}_db": v for k, ms in scores.items() for m, v in ms.items()},
        step=len(rows) + 1,
    )
    temporal = {}
    if "target_change_power" in totals:
        gt = totals["target_change_power"]
        for name in scores:
            power = totals[name + "_change_power"]
            dot = totals[name + "_change_dot"]
            temporal[name] = dict(
                change_rms_ratio=math.sqrt(power / gt),
                change_cosine=dot / math.sqrt(power * gt) if power else 0.0,
            )
        swanlab.log(
            {
                f"train/{k}_{metric}": v
                for k, ms in temporal.items()
                for metric, v in ms.items()
            },
            step=len(rows) + 2,
        )
    swanlab.finish()
    (out / "summary.json").write_text(
        json.dumps(dict(totals=totals, scores=scores, temporal=temporal))
    )
    print(scores, flush=True)


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "action", choices=("calibrate", "train", "merge", "score", "summarize")
    )
    for key in ("root", "manifest", "data", "base", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=3)
    p.add_argument("--features", type=int, default=256)
    p.add_argument("--rank", type=int, default=32)
    p.add_argument("--ridge", type=float, default=0.03)
    p.add_argument("--adaptive", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    a.out.mkdir(exist_ok=True)
    if a.action == "merge":
        merge_ranks(a)
        return
    c = Corpus(a.data / "grids")
    if a.action == "summarize":
        summarize(a.out, c.rows)
        return
    ids = c.later({}, False)
    if a.action == "calibrate":
        state = packet_stats(c, ids, a.features)
        torch.save({k: v.cpu() for k, v in state.items()}, a.out / "condition.pt")
        print("calibrated", len(ids), flush=True)
        return
    torch.set_float32_matmul_precision("high")
    state = torch.load(a.out / "condition.pt", map_location="cuda", weights_only=True)
    dc = DisplayCodec(a.root.parent / "cache/decoder.pt", "cuda")
    base = load_head(a.base)
    prior = RegionalGrids(a.data / "region", dc, c.rows)
    if a.action == "train":
        train(a, c, prior, base, state, ids)
    else:
        score(a, c, prior, base, state, dc)


if __name__ == "__main__":
    main()
