"""Train native-grid heads with real history over complete, shuffled train-set block passes."""

import argparse
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from local_cell_projection import LocalProjection
from score_sharp_packet import DisplayCodec, rgba
from score_grid_edges import scores as grid_errors


class SpatialProjection(LocalProjection):
    """Read the transmitted feature field at each query's coordinates within the encoded box."""

    def __init__(self, *args):
        super().__init__(*args)
        self.spatial = nn.Sequential(
            nn.Conv2d(8, 96, 3, padding=1), nn.SiLU(), nn.Conv2d(96, 96, 3, padding=1)
        )
        self.inject = nn.Linear(100, 384)

    def condition(self, code):
        global_condition = super().condition(code)
        feature = ((code - self.code_mean) / self.code_scale)[:, 8:].reshape(
            -1, 8, 15, 17
        )
        return global_condition, self.spatial(feature), code[:, :4] * 8

    def context(self, history, pos, condition):
        return self.point_context(
            history.transpose(0, 1), pos[None].expand(history.shape[1], -1), condition
        ).transpose(0, 1)

    def point_context(self, history, pos, condition):
        global_condition, field, box = condition
        xy = torch.stack((pos % 64, pos // 64), -1).float() * 16 + 8
        extent = (box[:, 2:] - box[:, :2]).clamp_min(1)
        uv = (xy - box[:, None, :2]) / extent[:, None]
        sample = F.grid_sample(
            field.float(),
            (uv * 2 - 1)[:, :, None],
            align_corners=False,
            padding_mode="border",
        )
        phase = (uv * uv.new_tensor([17, 15])).remainder(1) - 0.5
        local = self.inject(
            torch.cat((sample[:, :, :, 0].transpose(1, 2), uv.clamp(-1, 2), phase), -1)
        )
        x = (
            self.history(history)
            + self.position(pos)
            + global_condition[:, None]
            + local
        )
        return x

    def adjustment(self, x, pos):
        feat = self.expand(x)
        delta = torch.bmm(
            feat.reshape(len(pos), -1, self.weights.shape[1]),
            self.weights[self.tile_ids[pos]],
        )
        return delta.float().reshape(*x.shape[:2], 4, 256) * self.channel_scale

    def grid(self, history, pos, condition):
        x = self.context(history, pos, condition)
        return (
            history[..., None, -256:] + self.adjustment(x + self.mix(x), pos)
        ).flatten(-2)


class RegionalProjection(SpatialProjection):
    """Condition the native synthesis layer on the regional decoder's predicted innovation."""

    def __init__(self, *args, direct=False):
        super().__init__(*args)
        self.prior = nn.Sequential(nn.LayerNorm(1024), nn.Linear(1024, 384))
        self.direct = nn.Linear(384, 1024) if direct else None
        nn.init.zeros_(self.expand.weight)
        nn.init.zeros_(self.expand.bias)
        if self.direct is not None:
            nn.init.zeros_(self.direct.weight)
            nn.init.zeros_(self.direct.bias)

    def grid(self, history, pos, condition):
        hist, prior = history.split(1024, dim=-1)
        x = self.context(hist, pos, condition) + self.prior(prior)
        hidden = x + self.mix(x)
        correction = self.adjustment(hidden, pos)
        if self.direct is not None:
            correction = (
                correction
                + self.direct(hidden).float().unflatten(-1, (4, 256))
                * self.channel_scale
            )
        return (
            hist[..., None, -256:] + prior.unflatten(-1, (4, 256)) + correction
        ).flatten(-2)

    def point_grid(self, history, positions, condition, plan):
        hist, prior = history.split(1024, dim=-1)
        x = self.point_context(hist, positions, condition) + self.prior(prior)
        hidden = x + self.mix(x)
        coeff = self.expand(hidden).reshape(-1, 4, self.weights.shape[1])
        chunks = []
        groups, inverse = plan
        for cells, indices, used in groups:
            feats = coeff[indices].reshape(len(cells), -1, self.weights.shape[1])
            out = torch.bmm(feats, self.weights[self.tile_ids[cells]]).reshape(
                -1, 4, 256
            )
            chunks.append(out[used])
        delta = (
            torch.cat(chunks)[inverse].reshape(*positions.shape, 4, 256).float()
            * self.channel_scale
        )
        if self.direct is not None:
            delta = (
                delta
                + self.direct(hidden).float().unflatten(-1, (4, 256))
                * self.channel_scale
            )
        return (hist[..., None, -256:] + prior.unflatten(-1, (4, 256)) + delta).flatten(
            -2
        )


def projection_groups(positions):
    flat = positions.ravel()
    order = np.argsort(flat)
    ids, starts, counts = np.unique(flat[order], return_index=True, return_counts=True)
    groups = []
    pieces = []
    padded = 1
    while padded // 2 < counts.max():
        pick = (counts > padded // 2) & (counts <= padded)
        if pick.any():
            offset = np.arange(padded)[None, :]
            valid = offset < counts[pick, None]
            indices = order[
                starts[pick, None] + np.minimum(offset, counts[pick, None] - 1)
            ]
            groups.append(
                tuple(
                    torch.as_tensor(a, device="cuda")
                    for a in (ids[pick], indices, np.flatnonzero(valid))
                )
            )
            pieces.append(indices[valid])
        padded *= 2
    inverse = torch.as_tensor(np.argsort(np.concatenate(pieces)), device="cuda")
    return groups, inverse


def build_head(mode, *args):
    if mode in ("regional", "regional-direct"):
        return RegionalProjection(*args, direct=mode == "regional-direct")
    return (SpatialProjection if mode == "spatial" else LocalProjection)(*args)


def on_gpu(bits):
    return (
        torch.from_numpy(np.ascontiguousarray(bits)).view(torch.bfloat16).cuda().float()
    )


class Corpus:
    def __init__(self, path):
        self.rows = json.loads((path / "sources.json").read_text())
        if not all(
            (path / f"record-{i}.json").is_file() for i in range(len(self.rows))
        ):
            raise RuntimeError("train recordings are incomplete")
        self.grids = np.load(path / "grids.npy", mmap_mode="r")
        self.codes = np.load(path / "codes.npy", mmap_mode="r")
        self.mass = np.load(path / "mass.npy", mmap_mode="r")
        self.by_file = {Path(row["file"]).name: row for row in self.rows}

    def later(self, fixed, subset):
        batches = []
        for row in self.rows:
            n = row["blocks"]
            offset = row["offset"]
            if subset:
                start = fixed.get(
                    Path(row["file"]).name, max(1, min(n - 17, int(n * 0.48)))
                )
                batches.append(np.arange(offset + start, offset + start + 17))
            else:
                batches.append(np.arange(offset + 1, offset + n))
        return np.concatenate(batches)

    def coefficients(self, blocks, pos):
        indices = (blocks[:, None], pos[None])
        target = on_gpu(self.grids[indices]).transpose(0, 1)
        hist = on_gpu(self.grids[(blocks[:, None] - 1, pos[None])]).transpose(0, 1)
        return hist, target


def build_evaluation(root, corpus):
    items = []
    index = {}
    for i in range(3):
        record = torch.load(
            root.parent / "cache" / f"clip-{i}.pt",
            mmap=True,
            map_location="cpu",
            weights_only=True,
        )
        s = record["spec"]
        row = corpus.by_file[s["file"]]
        start = s["first_frame"] // 4
        index[s["file"]] = start + 1
        ids = np.arange(row["offset"] + start, row["offset"] + start + 18)
        grids = on_gpu(corpus.grids[ids]).reshape(-1, 36, 64, 1024)
        original_grids = record["truth"].float().cuda()
        audit = (grids - original_grids).square().mean().sqrt().item()
        target = record["target"].unflatten(0, (-1, 4))[1:]
        items.append((s, ids[1:], grids, on_gpu(corpus.codes[ids[1:]]), target, audit))
    return items, index


@torch.inference_mode()
def evaluate(head, items, dc, out, prior=None):
    result = {}
    for i, (spec, ids, grids, codes, gt, audit) in enumerate(items):
        x, y, r, b = spec["relative_box"]
        sx = slice(round(x * 1024), round(r * 1024))
        sy = slice(round(y * 576), round(b * 576))
        sq = base = full = 0.0
        n = 0
        panels = []
        originals = []
        codecs = []
        pos = torch.arange(36 * 64, device="cuda")
        for j in range(len(ids)):
            hist = grids[j].flatten(0, 1)
            if prior is not None:
                addition = prior.read(
                    ids[j : j + 1], np.arange(2304), codes[j : j + 1]
                )[:, 0]
                hist = torch.cat((hist, addition), -1)
            with torch.autocast("cuda", torch.bfloat16):
                g = head(hist, pos, head.condition(codes[j : j + 1]))
            im = dc.decode(g.reshape(1, 36, 64, 1024))
            ref = dc.decode(grids[j + 1 : j + 2])
            t = gt[j].cuda().float() / 255
            valid = (t.mean(1).diff(dim=0).abs() >= 5 / 255)[:, sy, sx]
            err = (im - t).square().mean(1)
            sq += err[1:, sy, sx][valid].double().sum().item()
            base += (ref - t).square().mean(1)[1:, sy, sx][valid].double().sum().item()
            full += err.double().mean().item()
            n += int(valid.sum())
            panels.append(rgba(im)[:, sy, sx])
            originals.append(rgba(t)[:, sy, sx])
            codecs.append(rgba(ref)[:, sy, sx])
        frames = np.concatenate(panels)
        truth = np.concatenate(originals)
        edges = grid_errors(truth, frames, (sx.start, sy.start), 16)
        result[str(i)] = dict(
            pixels=n,
            sse=sq,
            codec_sse=base,
            moving_db=-10 * math.log10(sq / n),
            codec_db=-10 * math.log10(base / n),
            full_db=-10 * math.log10(full / len(ids)),
            reference_grid_rmse=audit,
            **edges,
        )
        np.savez_compressed(
            out / f"clip-{i}.npz",
            frames=frames,
            original=truth,
            codec=np.concatenate(codecs),
        )
    return result


def pooled(scores):
    return -10 * math.log10(
        sum(r["sse"] for r in scores.values())
        / sum(r["pixels"] for r in scores.values())
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "data", "out"):
        p.add_argument(key, type=Path)
    p.add_argument(
        "--mode",
        choices=("local", "spatial", "regional", "regional-direct"),
        default="local",
    )
    p.add_argument(
        "--subset",
        action="store_true",
        help="Use 17 consecutive target blocks per train recording, including each original hand sequence.",
    )
    p.add_argument("--steps", type=int, default=9216)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--lr", type=float, default=0.0012)
    p.add_argument(
        "--init",
        type=Path,
        help="Start both continuation arms from these trained weights.",
    )
    p.add_argument(
        "--patch-detail",
        action="store_true",
        help="Supervise decoded local contrast and grid seams.",
    )
    p.add_argument(
        "--block-focus",
        action="store_true",
        help="Select the activity-biased cells independently for each block.",
    )
    p.add_argument(
        "--directions",
        type=Path,
        help="Initialize trainable output directions from training residuals.",
    )
    a = p.parse_args()
    if a.block_focus and not a.mode.startswith("regional"):
        p.error("--block-focus requires a regional head")
    if a.patch_detail and a.block_focus:
        p.error("the paired seam objective requires shared sorted positions")
    a.out.mkdir()
    torch.set_num_threads(2)
    torch.manual_seed(1957)
    rng = np.random.default_rng(3381)
    c = Corpus(a.data)
    evals, fixed = build_evaluation(a.root, c)
    all_ids = c.later(fixed, a.subset)
    assert all(np.isin(g[1], all_ids).all() for g in evals)
    codes = on_gpu(c.codes[all_ids])
    lookup = np.full(len(c.codes), -1, dtype=np.int64)
    lookup[all_ids] = np.arange(len(all_ids))
    # Estimate residual scale without duplicating the native grids.
    ss = torch.zeros(256, device="cuda")
    elements = 0
    for blocks in np.array_split(all_ids, min(128, len(all_ids))):
        pos = rng.choice(2304, 16, replace=False)
        hist, target = c.coefficients(blocks, pos)
        res = target.unflatten(-1, (4, 256)) - hist[..., None, -256:]
        ss += res.square().sum((0, 1, 2))
        elements += res.numel() // 256
    scale = (ss / elements).clamp_min(1e-6).sqrt()
    head = build_head(
        a.mode, (36, 64), 1, 96, codes.mean(0), codes.std(0).clamp_min(0.01), scale
    ).cuda()
    if a.init:
        state = torch.load(a.init, map_location="cpu", weights_only=True)
        if state["mode"] != a.mode:
            p.error("checkpoint and requested head modes differ")
        head.load_state_dict(state["model"])
    if a.directions:
        init = torch.load(a.directions, weights_only=True, map_location="cuda")
        with torch.no_grad():
            head.weights.copy_(
                init["directions"].float() * init["variance"].sqrt()[..., None] / scale
            )
    dc = DisplayCodec(a.root.parent / "cache/decoder.pt", "cuda")
    from native_edge_loss import NativeEdges

    edges = NativeEdges(dc.codec.basis) if a.patch_detail else None
    filter_rng = np.random.default_rng(2974)
    prior = None
    if a.mode.startswith("regional"):
        from region_prior_grid import RegionalGrids

        prior = RegionalGrids(a.data.parent / "region", dc, c.rows)
    opt = torch.optim.AdamW(head.parameters(), fused=True, weight_decay=0.001)
    import swanlab

    swanlab.init(
        project="shiyan-video",
        name=f"train{len(all_ids)}-{a.mode}-grid"
        + ("-pca" if a.directions else "")
        + ("-continue" if a.init else "")
        + ("-patch-detail" if a.patch_detail else "")
        + ("-block-focus" if a.block_focus else ""),
        mode="online",
        on_online_error="raise",
        config=dict(
            target_blocks=len(all_ids),
            train_recordings=len(c.rows),
            group_positions=64,
            activity_positions=64,
            per_block_activity=a.block_focus,
            model=a.mode,
            sequence_length=a.batch,
            steps=a.steps,
            peak_lr=a.lr,
            init=str(a.init) if a.init else None,
            patch_detail=a.patch_detail,
            output_initialization="training residual PCA" if a.directions else "random",
        ),
    )
    uniform = rng.permutation(2304).reshape(36, 64)
    batches = []
    elapsed = time.monotonic()
    processed = epoch = 0
    checks = {}
    focus_rng = np.random.default_rng(9843)
    if prior is not None:
        folder = a.out / "step-0"
        folder.mkdir()
        scores = evaluate(head, evals, dc, folder, prior)
        checks["0"] = dict(
            scores=scores, blocks_processed=0, epoch=0, pooled_db=pooled(scores)
        )
        print(0, 0, pooled(scores), flush=True)
    for step in range(1, a.steps + 1):
        if not batches:
            order = rng.permutation(all_ids)
            batches = list(np.split(order, np.arange(a.batch, len(order), a.batch)))[
                ::-1
            ]
            epoch += 1
        ids = batches.pop()
        wide = uniform[(epoch - 1) % 36]
        mass = c.mass[ids].astype(np.float32).mean(0).astype(np.float64) + 1e-8
        mass[wide] = 0
        focus = rng.choice(2304, 64, replace=False, p=mass / mass.sum())
        pos = np.sort(np.concatenate((wide, focus)))
        code = codes[torch.as_tensor(lookup[ids], device="cuda")]
        if a.block_focus:
            selected = []
            for sample in ids:
                prob = c.mass[sample].astype(np.float64) + 1e-8
                prob[wide] = 0
                selected.append(
                    np.concatenate(
                        (
                            wide,
                            focus_rng.choice(
                                2304, 64, replace=False, p=prob / prob.sum()
                            ),
                        )
                    )
                )
            pos = np.stack(selected)
            target = on_gpu(c.grids[ids[:, None], pos])
            hist = on_gpu(c.grids[ids[:, None] - 1, pos])
            hist = torch.cat((hist, prior.point_read(ids, pos, code)), -1)
            plan = projection_groups(pos)
            with torch.autocast("cuda", torch.bfloat16):
                pred = head.point_grid(
                    hist,
                    torch.as_tensor(pos, device="cuda"),
                    head.condition(code),
                    plan,
                )
        else:
            pos_t = torch.as_tensor(pos, device="cuda")
            hist, target = c.coefficients(ids, pos)
            if prior is not None:
                hist = torch.cat((hist, prior.read(ids, pos, code)), -1)
            with torch.autocast("cuda", torch.bfloat16):
                pred = head.grid(hist, pos_t, head.condition(code))
        loss = ((pred - target).unflatten(-1, (4, 256)) / scale.sqrt()).square().mean()
        edge_metrics = {}
        if edges is not None:
            filters = torch.as_tensor(
                filter_rng.choice(len(edges.filters), 64, replace=False),
                device=pred.device,
            )
            with torch.autocast("cuda", torch.bfloat16):
                contrast, seam = edges.loss(pred, target, pos, filters)
            detail = contrast + seam
            edge_weight = 0.5 * loss.detach() / detail.detach().clamp_min(1e-6)
            loss = loss + edge_weight * detail
            if step % 64 == 0:
                edge_metrics = {
                    "train/contrast_l1": contrast.item(),
                    "train/seam_l1": seam.item(),
                }
        lr = (
            a.lr
            * min(1, step / 96)
            * (0.1 + 0.45 * (1 + math.cos(math.pi * step / a.steps)))
        )
        opt.param_groups[0]["lr"] = lr
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 2)
        opt.step()
        processed += len(ids)
        if step % 64 == 0:
            swanlab.log(
                {
                    "train/loss": loss.item(),
                    "train/lr": lr,
                    "train/epoch": processed / len(all_ids),
                    "train/tokens_per_sec": processed / (time.monotonic() - elapsed),
                    **edge_metrics,
                },
                step=step,
            )
        if step in (256, 1024, 4096, a.steps):
            folder = a.out / f"step-{step}"
            folder.mkdir()
            temp = a.out / "weights.tmp"
            torch.save(dict(model=head.state_dict(), mode=a.mode, step=step), temp)
            temp.replace(a.out / "weights.pt")
            scores = evaluate(head, evals, dc, folder, prior)
            checks[str(step)] = dict(
                scores=scores,
                blocks_processed=processed,
                epoch=processed / len(all_ids),
                pooled_db=pooled(scores),
            )
            (a.out / "scores.json").write_text(json.dumps(checks))
            swanlab.log({"train/hand_motion_psnr": pooled(scores)}, step=step)
            print(step, processed / len(all_ids), pooled(scores), flush=True)
    swanlab.finish()


if __name__ == "__main__":
    main()
