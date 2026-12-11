"""Fit the same train blocks and full-frame visual head with fixed-window or full supervision."""

import argparse
import hashlib
import json
import math
from itertools import islice
from pathlib import Path

import numpy as np
import torch

from full_dense_readout import base_grid
from native_transport import NativeHead, apply_head
from prepare_train_grids import Segments
from region_prior_grid import RegionalGrids
from scale_local_projection import Corpus
from score_full_train_projection import load_head
from score_sharp_packet import DisplayCodec


@torch.inference_mode()
def blocks(root, data, dc, base):
    c = Corpus(data / "grids")
    prior = RegionalGrids(data / "region", dc, c.rows)
    records = {Path(row["file"]).name: i for i, row in enumerate(c.rows)}
    sites = np.arange(2304)
    pos = torch.as_tensor(sites, device="cuda")
    result = []
    for i in range(3):
        movie = torch.load(
            root.parent / "cache" / f"clip-{i}.pt", mmap=True, weights_only=True
        )
        spec = movie["spec"]
        rec = records[spec["file"]]
        row = c.rows[rec]
        origin = np.load(data / "native-crops" / f"{rec}-xy.npy", mmap_mode="r")
        for j in range(1, 18):
            index = spec["first_frame"] // 4 + j
            code, h, z = base_grid(
                c, prior, base, np.array([row["offset"] + index]), sites, pos
            )
            grids = [v.transpose(0, 1).reshape(1, 36, 64, 1024).cpu() for v in (h, z)]
            gt = movie["target"][4 * j : 4 * j + 4]
            result.append((code.cpu(), *grids, gt, origin[index - 1].tolist()))
    return result


def weight_map(gt, origin, policy):
    # All four frame losses use the same spatial support. Temporal variation only
    # distributes half the weight within that support.
    y = gt.mean(2)
    change = y.diff(dim=1).abs().amax(1, keepdim=True)
    support = torch.ones_like(change)
    if policy == "window":
        x, y = origin
        support.zero_()
        support[:, :, y + 16 : y + 112, x + 16 : x + 112] = 1
    uniform = support / support.sum()
    moving = support * change
    weights = 0.5 * uniform + 0.5 * (moving + 1e-8 * support) / (
        moving.sum() + 1e-8 * support.sum()
    )
    return weights


def repeated_blocks(data):
    rng = np.random.default_rng(939)
    while True:
        for i in reversed(rng.permutation(len(data))):
            yield data[i]


def all_blocks(c, manifest, data, out, dc, base):
    prior = RegionalGrids(data / "region", dc, c.rows)
    xy = [
        np.load(data / "native-crops" / f"{i}-xy.npy", mmap_mode="r")
        for i in range(len(c.rows))
    ]
    original_crops = [
        np.load(data / "native-crops" / f"{i}-truth.npy", mmap_mode="r")
        for i in range(len(c.rows))
    ]
    segments = Segments(manifest, c.rows, 0, 1, out)
    loader = iter(
        torch.utils.data.DataLoader(
            segments,
            batch_size=None,
            shuffle=True,
            num_workers=2,
            prefetch_factor=1,
            multiprocessing_context="spawn",
            generator=torch.Generator().manual_seed(939),
        )
    )
    sites = np.arange(2304)
    pos = torch.as_tensor(sites, device="cuda")
    seen = set()
    digest = hashlib.sha256()
    while group := list(islice(loader, 4)):
        # Interleave distant recordings while reading each contiguous segment once.
        lanes = []
        for rec, start, raw in group:
            targets = raw.unflatten(0, (-1, 4))[1:]
            if targets.shape[-3:] != (576, 1024, 3):
                raise ValueError("unexpected IKEA reference size")
            lanes.append((rec, max(start, 1), targets))
        for k in range(max(len(v) for _, _, v in lanes)):
            for rec, start, targets in lanes:
                if k >= len(targets):
                    continue
                index = start + k
                block = c.rows[rec]["offset"] + index
                if block in seen:
                    raise ValueError(f"repeated training block {block}")
                x, y = map(int, xy[rec][index - 1])
                target = targets[k]
                if k == 0 and not np.array_equal(
                    target[:, y : y + 128, x : x + 128].numpy(),
                    original_crops[rec][index - 1],
                ):
                    raise ValueError(
                        f"original training target mismatch in block {block}"
                    )
                seen.add(block)
                digest.update(int(block).to_bytes(8, "little"))
                with torch.no_grad():
                    code, h, z = base_grid(
                        c, prior, base, np.array([block]), sites, pos
                    )
                    grids = [v.transpose(0, 1).reshape(1, 36, 64, 1024) for v in (h, z)]
                yield code, *grids, target.permute(0, 3, 1, 2), (x, y)
    if seen != set(c.later({}, False).tolist()):
        raise ValueError("incomplete training pass")
    (out / "observed-pass.json").write_text(
        json.dumps(dict(blocks=len(seen), sha256=digest.hexdigest()))
    )


def main():
    import swanlab
    from lpips import LPIPS

    p = argparse.ArgumentParser(description=__doc__)
    for key in (
        "root",
        "cache",
        "base",
        "state",
        "checkpoint",
        "perceptual_cache",
        "out",
    ):
        p.add_argument(key, type=Path)
    p.add_argument("policy", choices=("window", "full"))
    p.add_argument("--steps", type=int)
    p.add_argument(
        "--manifest",
        type=Path,
        help="Stream a full pass over the train split instead of repeating the three hand clips.",
    )
    a = p.parse_args()
    a.out.mkdir(exist_ok=True)
    torch.set_num_threads(1)
    torch.manual_seed(931)
    torch.hub.set_dir(str(a.perceptual_cache))
    dc = DisplayCodec(a.root.parent / "cache/decoder.pt", "cuda")
    dc.refine.requires_grad_(False)
    dc.codec.requires_grad_(False)
    base = load_head(a.base)
    if a.manifest is None:
        data = blocks(a.root, a.cache, dc, base)
        samples = repeated_blocks(data)
        count = len(data)
        total_steps = a.steps or 1024
    else:
        c = Corpus(a.cache / "grids")
        samples = all_blocks(c, a.manifest, a.cache, a.out, dc, base)
        count = sum(row["blocks"] - 1 for row in c.rows)
        total_steps = a.steps or math.ceil(count / 2)
        if total_steps > math.ceil(count / 2):
            p.error("a corpus run supports one pass")
    if total_steps < 1:
        p.error("at least one optimizer update is required")
    # Reusing ordinary tensors here permits saving the frozen network inputs for backward.
    state = torch.load(a.state, map_location="cuda", weights_only=True)
    net = NativeHead("transport_lpips").cuda().train()
    net.load_state_dict(
        torch.load(a.checkpoint, map_location="cuda", weights_only=True)
    )
    perceptual = (
        LPIPS(net="squeeze", version="0.1", spatial=True, verbose=False)
        .cuda()
        .eval()
        .requires_grad_(False)
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.0003, fused=True)
    swanlab.init(
        project="shiyan-video",
        name=f"full-frame-coverage-{a.policy}-{count}",
        mode="online",
        on_online_error="raise",
        config=dict(
            blocks=count,
            policy=a.policy,
            steps=total_steps,
            lpips=0.05,
            batch=2,
            height=576,
            width=1024,
        ),
    )
    for step in range(1, total_steps + 1):
        lr = (
            0.0003
            * min(step / 60, 1)
            * (0.12 + 0.44 * (1 + math.cos(math.pi * step / total_steps)))
        )
        opt.param_groups[0]["lr"] = lr
        opt.zero_grad(set_to_none=True)
        loss_sum = 0
        batch = min(2, count - 2 * (step - 1)) if a.manifest else 2
        for _ in range(batch):
            code, h, z, target, origin = next(samples)
            h, z, code = [t.to("cuda").clone() for t in (h, z, code)]
            gt = target.cuda().float()[None] / 255
            weights = weight_map(gt, origin, a.policy)
            with torch.autocast("cuda", torch.bfloat16):
                grid = apply_head(net, dc, h, z, code, code.new_zeros(1, 2), state)
                pred = dc.decode(grid).reshape_as(gt)
            fidelity = (pred - gt).abs().mean(dim=(1, 2))
            feature = perceptual(pred[0], gt[0], normalize=True).mean(dim=0)
            objective = ((fidelity + 0.05 * feature) * weights[0]).sum()
            (objective / batch).backward()
            loss_sum += objective.detach().item() / batch
        norm = torch.nn.utils.clip_grad_norm_(
            net.parameters(), 1, error_if_nonfinite=True
        )
        opt.step()
        if step == 1 or step % 32 == 0:
            metrics = {
                "train/loss": loss_sum,
                "train/lr": lr,
                "train/grad_norm": norm.item(),
                "train/peak_gib": torch.cuda.max_memory_allocated() / 2**30,
            }
            swanlab.log(metrics, step=step)
            print(step, json.dumps(metrics), flush=True)
        if step in (128, 512, 4096, 8192, total_steps):
            checkpoint = a.out / f"transport_lpips-{step}.pt"
            temporary = checkpoint.with_suffix(".tmp")
            torch.save(net.state_dict(), temporary)
            temporary.replace(checkpoint)
    if (
        a.manifest
        and total_steps == math.ceil(count / 2)
        and next(samples, None) is not None
    ):
        raise ValueError("unexpected block after complete pass")
    swanlab.finish()


if __name__ == "__main__":
    main()
