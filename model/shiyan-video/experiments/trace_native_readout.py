"""Trace a frozen native visual head on paired real training hands by replacing one tensor at a time."""

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from allocate_detail_rank import VariableRankProjection
from dense_packet_readout import DensePacketReadout
from prepare_train_grids import packets
from pretrain_visual import read_frames
from refit_native_packet import Receiver
from region_codec import RegionCodec
from score_full_train_projection import load_head
from score_sharp_packet import DisplayCodec, rgba


def row_projector(rows):
    # Only directions with a measured singular value can explain target detail.
    # In particular, padding a variable-rank matrix must add zero directions.
    unit = F.normalize(rows, dim=-1)
    gram = unit @ unit.transpose(1, 2)
    values, vectors = torch.linalg.eigh(gram)
    keep = values > values[:, -1:] * 1e-6
    inv_s = torch.where(keep, values.clamp_min(1e-20).rsqrt(), 0)
    return (vectors * inv_s[:, None]).transpose(1, 2) @ unit


def patch_operators(base, packed, selected):
    scale = base.channel_scale.flatten().repeat(4)
    width = base.weights.shape[1]
    expanded = base.expand.weight.T.reshape(-1, 4, width)
    ranks = packed["ranks"]
    starts = ranks.cumsum(0) - ranks
    native = {n: [] for n in (1, 2, 4)}
    shared, output = [], []
    for p in selected.split(12):
        built = torch.einsum("ifr,prc->pifc", expanded, base.weights[base.tile_ids[p]])
        built = built.flatten(2) + base.direct.weight.T
        built = built * scale
        # Give each consecutive group a separate hidden activation, preserving
        # the actual output weights, channels and spatial location.
        for groups in native:
            n, hidden, _ = built.shape
            slices = built.reshape(n, hidden, groups, 1024 // groups).transpose(1, 2)
            native[groups].append(
                row_projector(slices.flatten(0, 1)).reshape_as(slices)
            )
        index = torch.arange(int(ranks[selected].max()), device=p.device)
        keep = index[None] < ranks[p, None]
        ix = (starts[p, None] + index[None]).clamp_max(len(packed["right"]) - 1)
        right = packed["right"][ix].float() * keep[:, :, None]
        left = packed["left"][ix].float()[:, :, :-1].transpose(1, 2)
        shared.append(left @ right)
        output.append(row_projector(right))
    return (
        {k: torch.cat(v) for k, v in native.items()},
        torch.cat(shared),
        torch.cat(output),
    )


def closest(error, basis):
    return (error @ basis.transpose(-1, -2)) @ basis


def separate_frames(error, basis):
    cells, groups, _, width = basis.shape
    e = error.reshape(cells, -1, groups, width).transpose(1, 2)
    out = closest(e, basis)
    return out.transpose(1, 2).reshape_as(error)


@torch.inference_mode(False)
@torch.enable_grad()
def trace_gradients(head, hist, region, code, pos, target):
    hist, region, target, pos = [v.clone() for v in (hist, region, target, pos)]
    code = code.clone().requires_grad_()
    names = (
        "code.0",
        "code.2",
        "spatial.0",
        "spatial.2",
        "inject",
        "history.1",
        "prior.1",
        "mix.1",
        "mix.3",
        "expand",
        "direct",
    )
    layers, handles = {"packet": code}, []

    def save(name):
        def hook(module, args, output):
            layers[name] = output

        return hook

    for name in names:
        handles.append(head.get_submodule(name).register_forward_hook(save(name)))
    try:
        with torch.autocast("cuda", torch.bfloat16):
            z = head.grid(torch.cat((hist, region), -1), pos, head.condition(code))
        error = (z - target).unflatten(-1, (4, 256)) / head.channel_scale.sqrt()
        loss = error.square().mean()
        grads = torch.autograd.grad(loss, tuple(layers.values()))
        return {
            name: {
                "rms": float(g.float().square().mean().sqrt()),
                "nonzero": float((g != 0).float().mean()),
            }
            for name, g in zip(layers, grads)
        }
    finally:
        for handle in handles:
            handle.remove()


def insert(grid, cells, extra):
    rv = grid.clone()
    rv[cells] += extra
    return rv


def best_shared(residual, gate, weights, inside):
    # One shared vector for the entire block. Use only the real hand area's grid
    # cells for the fit. Retain a one-cell-or-larger context for RGB decoding.
    w = weights[inside]
    g = gate[inside, :, 0]
    gram = torch.einsum("pb,pij->bij", g.square(), w @ w.transpose(1, 2))
    rhs = ((residual[inside] @ w.transpose(1, 2)) * g[:, :, None]).sum(0)
    solution = torch.linalg.pinv(gram, hermitian=True, rtol=1e-6) @ rhs.unsqueeze(-1)
    return gate * (solution.squeeze(-1)[None] @ weights)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "manifest", "base", "weights", "out"):
        parser.add_argument(key, type=Path)
    a = parser.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    cv2.setNumThreads(1)
    rows = {
        Path(r["file"]).name: r for r in json.loads(a.manifest.read_text())["train"]
    }
    dc = DisplayCodec(a.root.parent / "cache/decoder.pt", "cuda")
    region = RegionCodec().cuda().eval()
    region.load_state_dict(
        torch.load(a.root / "full-region-epoch/weights.pt", weights_only=True)
    )
    base = load_head(a.base)
    packed = torch.load(a.weights / "global-packed.pt", weights_only=True)
    matrices = VariableRankProjection(packed).cuda()
    packed = {k: t.cuda() for k, t in packed.items()}
    state = torch.load(
        a.weights / "condition.pt", map_location="cuda", weights_only=True
    )
    positions = np.arange(2304)
    pos = torch.as_tensor(positions, device="cuda")
    with torch.inference_mode(False):
        gradient_head = load_head(a.base)
    aggregate, records, gradients = {}, [], []
    for i in range(3):
        spec = torch.load(
            a.root.parent / "cache" / f"clip-{i}.pt", mmap=True, weights_only=True
        )["spec"]
        row = rows[spec["file"]]
        start = spec["first_frame"] // 4 + 1
        x, y, r, b = [
            round(v * n) for v, n in zip(spec["relative_box"], (1024, 576, 1024, 576))
        ]
        cx, cy = pos % 64, pos // 64

        def box(halo):
            return (
                (cx >= x // 16 - halo)
                & (cx <= (r - 1) // 16 + halo)
                & (cy >= y // 16 - halo)
                & (cy <= (b - 1) // 16 + halo)
            )

        selected = torch.where(box(3))[0]
        inside = box(0)[selected]
        base_span, shared_map, output_span = patch_operators(base, packed, selected)
        raw = read_frames(
            a.manifest.parent / row["file"],
            (start - 1) * 4,
            72,
            native=True,
            max_edge=1024,
        )
        raw = torch.as_tensor(raw).reshape(18, 4, 576, 1024, 3).cuda()
        frames = raw.permute(0, 1, 4, 2, 3)
        with torch.autocast("cuda", torch.bfloat16):
            encoded = (
                dc.codec.encode_blocks(frames.float() / 255)[0][:, 0]
                .contiguous()
                .bfloat16()
            )
            prev_rgb = dc.codec.decode_blocks(encoded[:-1, None])[0].clamp(0, 1)
        prev_rgb = (
            prev_rgb.float().mul(255).round().byte().permute(0, 1, 3, 4, 2).contiguous()
        )
        all_codes = packets(region, prev_rgb, raw[1:]).float()
        frames = frames[1:]
        totals, panels = {}, {}
        for off in range(0, 17, 2):
            target = frames[off : off + 2].cuda().float() / 255
            rgb = target[..., y:b, x:r]
            end = off + len(target)
            code = all_codes[off:end]
            hist = encoded[off:end].float().reshape(-1, 2304, 1024).transpose(0, 1)
            real = (
                encoded[off + 1 : end + 1]
                .float()
                .reshape(-1, 2304, 1024)
                .transpose(0, 1)
            )
            fields = []
            for j in range(off, end):
                recv = Receiver(
                    region,
                    base,
                    dc,
                    encoded[j],
                    prev_rgb[j].cpu().numpy(),
                    all_codes[j],
                )
                fields.append(recv.regional_grid(all_codes[j]).flatten(0, 1))
            regional = torch.stack(fields, 1)
            with torch.autocast("cuda", torch.bfloat16):
                z = base.grid(
                    torch.cat((hist, regional), -1), pos, base.condition(code)
                ).float()
            if off == 0:
                gradients.append(
                    trace_gradients(
                        gradient_head,
                        hist[selected, :1],
                        regional[selected, :1],
                        code[:1],
                        pos[selected],
                        real[selected, :1],
                    )
                )
            previous = hist[..., -256:].repeat(1, 1, 4)
            gate = DensePacketReadout.activity(z, hist[..., -256:])[..., None]
            design = F.pad(
                ((code - state["mean"]) / state["std"]) @ state["projection"],
                (0, 1),
                value=1,
            )
            addition = matrices(design[None].expand(len(pos), -1, -1))
            learned = z + gate * addition
            # Fix the predicted direction, fit only its scalar strength at each site.
            d = addition[selected]
            gstar = ((real[selected] - z[selected]) * d).sum(
                -1, keepdim=True
            ) / d.square().sum(-1, keepdim=True).clamp_min(1e-12)
            err = real[selected] - learned[selected]
            with torch.autocast("cuda", torch.bfloat16):
                context = base.context(hist, pos, base.condition(code)) + base.prior(
                    regional
                )
                before_mix = (
                    base.adjustment(context, pos)
                    + base.direct(context).float().unflatten(-1, (4, 256))
                    * base.channel_scale
                )
            outputs = {
                "history": previous,
                "regional": previous + regional,
                "bypass_mix": previous + regional + before_mix.flatten(-2),
                "baseline": z,
                "ideal_base_hidden": insert(
                    z,
                    selected,
                    separate_frames(real[selected] - z[selected], base_span[1]),
                ),
                "ideal_base_pairs": insert(
                    z,
                    selected,
                    separate_frames(real[selected] - z[selected], base_span[2]),
                ),
                "ideal_base_frames": insert(
                    z,
                    selected,
                    separate_frames(real[selected] - z[selected], base_span[4]),
                ),
                "learned": learned,
                "unit_gate": z + addition,
                "ideal_gain": insert(learned, selected, (gstar - gate[selected]) * d),
                "ideal_shared": insert(
                    learned,
                    selected,
                    best_shared(err, gate[selected], shared_map, inside),
                ),
                "ideal_site": insert(learned, selected, closest(err, output_span)),
                "codec": real,
            }
            mask = rgb.mean(2).diff(dim=1).abs() >= 5 / 255
            n = int(mask.sum())
            totals["n"] = totals.get("n", 0) + n
            for key, grid in outputs.items():
                decoded = dc.decode(
                    grid.transpose(0, 1).reshape(-1, 36, 64, 1024)
                ).reshape_as(target)[..., y:b, x:r]
                sse = (
                    ((decoded - rgb).square().mean(2)[:, 1:][mask])
                    .double()
                    .sum()
                    .item()
                )
                totals[key] = totals.get(key, 0.0) + sse
                panels.setdefault(key, []).append(rgba(decoded.flatten(0, 1)))
            panels.setdefault("original", []).append(rgba(rgb.flatten(0, 1)))
        np.savez_compressed(
            a.out / f"clip-{i}.npz", **{k: np.concatenate(v) for k, v in panels.items()}
        )
        for k, v in totals.items():
            aggregate[k] = aggregate.get(k, 0) + v
        records.append(dict(file=row["file"], first_frame=start * 4, **totals))
        print("finished", i, totals["n"], flush=True)
    scores = {
        k: 10 * math.log10(aggregate["n"] / v) for k, v in aggregate.items() if k != "n"
    }
    (a.out / "summary.json").write_text(
        json.dumps(
            dict(
                records=records,
                pixels=aggregate["n"],
                scores=scores,
                gradients=gradients,
            ),
            indent=2,
        )
    )
    import swanlab

    swanlab.init(
        project="shiyan-video",
        name="visual-head-layer-and-frame-interventions",
        mode="online",
        on_online_error="raise",
    )
    swanlab.log({f"train_hand/{k}_psnr_db": v for k, v in scores.items()}, step=1)
    swanlab.log(
        {
            f"probe_gradient/{k}_rms": float(
                np.median([g[k]["rms"] for g in gradients])
            )
            for k in gradients[0]
        },
        step=2,
    )
    swanlab.finish()
    print(scores, flush=True)


if __name__ == "__main__":
    main()
