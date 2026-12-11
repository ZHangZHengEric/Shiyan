"""Test direct reads of decoded, strictly earlier codec features on fixed reconstruction crops."""

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from pretrain_visual import read_frames
from score_sharp_packet import DisplayCodec, rgba

LAGS = (1, 2, 4, 8, 16, 32, 64, 128)


def bank_from_history(hint, history, matcher):
    """Every pair contains an unchanged texture and the same texture aligned to the hint."""
    height, width = hint.shape[:2]
    xy = np.stack(np.meshgrid(np.arange(width), np.arange(height)), -1).astype("f")
    gray = cv2.cvtColor(hint, cv2.COLOR_RGB2GRAY)
    bank = [hint]
    for source in history:
        flow = matcher.calc(gray, cv2.cvtColor(source, cv2.COLOR_RGB2GRAY), None)
        warp = cv2.remap(
            source, xy + flow, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
        )
        bank.extend((source, warp))
    return np.stack(bank)


@torch.inference_mode()
def prepare(args):
    corpus = json.loads(args.manifest.read_text())["train"]
    by_file = {Path(r["file"]).name: r["file"] for r in corpus}
    codec = DisplayCodec(args.cache / "decoder.pt", "cuda")
    matcher = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    for i in range(3):
        clip = torch.load(args.cache / f"clip-{i}.pt", mmap=True, weights_only=True)
        spec = clip["spec"]
        start = spec["first_frame"]
        x, y, r, b = (
            round(v * w) for v, w in zip(spec["relative_box"], (1024, 576, 1024, 576))
        )
        lag = max(LAGS)
        if start < lag or start % 4:
            raise ValueError("clip needs aligned causal preroll")
        frames = read_frames(
            args.manifest.parent / by_file[Path(spec["file"]).name],
            start - lag,
            lag + 72,
            native=True,
            max_edge=1024,
        )
        with np.load(args.source / f"clip-{i}.npz") as packed:
            original, decoded, hint = (
                packed[k] for k in ("original", "codec", "frames")
            )
        if not np.array_equal(frames[lag + 4 :, y:b, x:r], original):
            raise ValueError("decoded original failed exact timestamp / crop check")
        # Encode with native 16-pixel alignment and a halo for codec convolutions.
        u, v = max(0, x // 16 * 16 - 48), max(0, y // 16 * 16 - 48)
        right, bottom = (
            min(1024, (r + 15) // 16 * 16 + 48),
            min(576, (b + 15) // 16 * 16 + 48),
        )
        coded = []
        for j in range(0, len(frames), 4):
            rgb = torch.from_numpy(frames[j : j + 4, v:bottom, u:right].copy()).cuda()
            grid = codec.codec.encode_blocks(
                rgb.permute(0, 3, 1, 2)[None].float() / 255
            )[0][0]
            coded.append(
                rgba(codec.decode(grid.bfloat16().float()))[
                    :, y - v : b - v, x - u : r - u
                ]
            )
        coded = np.concatenate(coded)
        mae = np.abs(coded[lag + 4 :].astype("f") - decoded).mean()
        if mae > 0.5:
            raise ValueError(f"codec crop differs by {mae:.3f} gray levels")
        bank = np.lib.format.open_memmap(
            args.out / f"bank-{i}.npy",
            mode="w+",
            dtype="u1",
            shape=(len(hint), 1 + 2 * len(LAGS), *hint.shape[1:]),
        )
        for j, image in enumerate(hint):
            block_start = lag + 4 + 4 * (j // 4)
            ids = block_start - np.array(LAGS)
            assert ids.min() >= 0 and np.all(ids < block_start)
            bank[j] = bank_from_history(image, coded[ids], matcher)
        bank.flush()
        (args.out / f"clip-{i}.json").write_text(
            json.dumps(
                dict(
                    file=spec["file"],
                    first_scored_frame=start + 4,
                    codec_crop_mae=float(mae),
                    lags=LAGS,
                )
            )
        )
        print(i, spec["file"], round(float(mae), 4), flush=True)


def features(bank):
    # B x K x 3 x H x W. Score on overlapping neighborhoods, aggregate every four pixels.
    b, k, _, h, w = bank.shape
    source = bank.flatten(0, 1)
    hint = bank[:, :1].expand_as(bank).reshape_as(source)

    def detail(t):
        return (
            (t - F.avg_pool2d(t, 5, 1, 2, count_include_pad=False)).abs().mean(1, True)
        )

    dist = (hint - source).abs()
    cost = F.avg_pool2d(dist.mean(1, True), 9, 1, 4, count_include_pad=False)
    age = source.new_tensor(
        [0] + [np.log2(lag + 1) / 8 for lag in LAGS for _ in range(2)]
    )
    warped = source.new_tensor([0] + [v for _ in LAGS for v in (0, 1)])
    own = (torch.arange(k, device=source.device) == 0).float()
    tags = (
        torch.stack([own, age, warped], -1)
        .repeat(b, 1)[:, :, None, None]
        .expand(-1, -1, h // 4, w // 4)
    )
    fine = F.avg_pool2d(
        torch.cat([hint, source, dist, cost, detail(hint), detail(source)], 1), 4, 4
    )
    return torch.cat([fine, tags], 1).reshape(b, k, -1, h // 4, w // 4)


class TextureScore(nn.Sequential):
    def __init__(self, channels):
        super().__init__(
            nn.Conv2d(channels, 32, 1),
            nn.SiLU(),
            nn.Conv2d(32, 32, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(32, 1, 1),
        )

    def score(self, x):
        b, k, _, h, w = x.shape
        return self(x.flatten(0, 1)).reshape(b, k, h, w)


def output(candidates, scores):
    indices = F.interpolate(
        scores, size=candidates.shape[-2:], mode="bilinear", align_corners=False
    ).argmax(1, keepdim=True)
    return candidates.gather(1, indices[:, :, None].expand(-1, -1, 3, -1, -1)).squeeze(
        1
    )


def channel_tensor(x):
    return torch.from_numpy(np.array(x, copy=True)).cuda().movedim(-1, -3).float() / 255


def fit(args):
    arrays = []
    for i in range(3):
        src = np.load(args.source / f"clip-{i}.npz")
        bank = np.load(args.out / f"bank-{i}.npy", mmap_mode="r")
        feats, costs = [], []
        for j in range(0, len(bank), 4):
            x = channel_tensor(bank[j : j + 4])
            target = channel_tensor(src["original"][j : j + 4])[:, None]
            feats.append(features(x).half())
            # Mean squared RGB error on overlapping 9x9 neighborhoods, in gray levels.
            costs.append(
                F.avg_pool2d(
                    (x - target).square().mean(2), 9, 1, 4, count_include_pad=False
                )[:, :, 2::4, 2::4]
                * 255**2
            )
        arrays.append((bank, torch.cat(feats), torch.cat(costs), src))
    files = [
        json.loads((args.out / f"clip-{i}.json").read_text())["file"] for i in range(3)
    ]
    if len(set(files)) != 3:
        raise ValueError(
            "requires three distinct recordings for leave-one-recording-out"
        )
    metrics = {}
    for i, (bank, feat, cost, src) in enumerate(arrays):
        train_x = torch.cat([xx for j, (_, xx, _, _) in enumerate(arrays) if j != i])
        train_y = torch.cat([yy for j, (_, _, yy, _) in enumerate(arrays) if j != i])
        torch.manual_seed(1729)
        net = TextureScore(feat.shape[2]).cuda()
        errors = TextureScore(feat.shape[2]).cuda()
        errors.load_state_dict(net.state_dict())
        opt = torch.optim.AdamW([*net.parameters(), *errors.parameters()], lr=0.001)
        for step in range(args.steps):
            ids = torch.randint(len(train_x), (8,), device=feat.device)
            ranks = net.score(train_x[ids].float())
            y = train_y[ids]
            # Directly supervise relative patch errors even on candidates the gate rarely uses.
            estimated = errors.score(train_x[ids].float())
            difference = (y[:, :1] + 4).log() - (y + 4).log()
            regression = F.smooth_l1_loss(estimated - estimated[:, :1], difference)
            # Relative costs retain incentives on scarce sharp features without
            # allowing high error outliers to dominate a majority of flat patches.
            y = (y - y.amin(1, keepdim=True)) / (y.mean(1, keepdim=True) + 4)
            loss = (ranks.softmax(1) * y).sum(1).mean() + regression
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        torch.save(net.state_dict(), args.out / f"score-excluding-{i}.pt")
        torch.save(errors.state_dict(), args.out / f"errors-excluding-{i}.pt")
        rows = {}
        with torch.inference_mode():
            for j in range(0, len(bank), 4):
                x = channel_tensor(bank[j : j + 4])
                pred = net.score(feat[j : j + 4].float())
                estimated = errors.score(feat[j : j + 4].float())
                oracle = -cost[j : j + 4]
                for key, val in {
                    "last_select": output(x[:, :3], pred[:, :3]),
                    "history_select": output(x, pred),
                    "last_regression": output(x[:, :3], estimated[:, :3]),
                    "history_regression": output(x, estimated),
                    "last_oracle": output(x[:, :3], oracle[:, :3]),
                    "history_oracle": output(x, oracle),
                }.items():
                    rows.setdefault(key, []).append(rgba(val))
        rows = {k: np.concatenate(v) for k, v in rows.items()}
        rows.update(original=src["original"], codec=src["codec"], hint=src["frames"])
        np.savez_compressed(args.out / f"clip-{i}.npz", **rows)
        # A scoring proxy for a revealed surface: at the same pixel actual RGB now
        # resembles an older frame and differs from the most recent reference.
        real = rows["original"].astype("f")
        last = np.abs(real - bank[:, 1]).mean(-1)
        older = np.abs(real[:, None] - bank[:, 7::2]).mean(-1).min(1)
        moving = np.zeros_like(last, dtype=bool)
        moving[1:] = np.abs(np.diff(real.mean(-1), axis=0)) >= 5
        moving[::4] = False
        reveal = moving & (last >= 20) & (older <= 6)
        for k, o in rows.items():
            if k == "original":
                continue
            error = np.square(o - real).mean(-1)
            s = metrics.setdefault(k, np.zeros(4))
            s += np.array(
                [
                    error[moving].sum(dtype="d"),
                    moving.sum(),
                    error[reveal].sum(dtype="d"),
                    reveal.sum(),
                ]
            )
        print(i, int(reveal.sum()), int(moving.sum()), flush=True)
    with (args.out / "visibility.tsv").open("w") as f:
        table = csv.writer(f, delimiter="\t", lineterminator="\n")
        table.writerow(
            [
                "method",
                "motion_pixels",
                "motion_psnr_db",
                "revealed_pixels",
                "revealed_psnr_db",
            ]
        )
        for k, (a, n, b, m) in metrics.items():
            table.writerow(
                [
                    k,
                    int(n),
                    round(10 * np.log10(255**2 * n / a), 5),
                    int(m),
                    round(10 * np.log10(255**2 * m / b), 5),
                ]
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "fit"))
    for arg in ("cache", "manifest", "source", "out"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--steps", type=int, default=384)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    args.out.mkdir(exist_ok=True, parents=True)
    (prepare if args.action == "prepare" else fit)(args)
