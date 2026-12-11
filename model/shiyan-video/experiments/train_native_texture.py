"""Train a native texture synthesis branch on varied seen blocks and score untouched training frames."""

import argparse
import json
import math
from pathlib import Path
import time

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from native_texture_head import NativeTextureHead
from native_detail_synthesis import NativeDetailHead, VideoPatchCritic
from pretrain_visual import read_frames
from refit_native_packet import Receiver
from prepare_train_grids import packets
from region_codec import RegionCodec
from score_full_train_projection import load_head
from score_sharp_packet import DisplayCodec, rgba
from shifted_patch_supervision import edge_loss


def gpu(x):
    return torch.from_numpy(np.ascontiguousarray(x)).cuda()


@torch.inference_mode()
def prepare(root, manifest, weights, dc, many):
    region = RegionCodec().cuda().eval()
    region.load_state_dict(
        torch.load(root / "full-region-epoch/weights.pt", weights_only=True)
    )
    head = load_head(weights)
    specs = [
        torch.load(
            root.parent / "cache" / f"clip-{i}.pt", mmap=True, weights_only=True
        )["spec"]
        for i in range(3)
    ]
    fixed = {s["file"]: (i, s) for i, s in enumerate(specs)}
    data = []
    panels = [[] for _ in specs]
    for row in json.loads(manifest.read_text())["train"]:
        key = Path(row["file"]).name
        which, spec = fixed.get(key, (None, None))
        if not many and spec is None:
            continue
        count = row["used_frames"] // 4
        start = (
            spec["first_frame"] // 4
            if spec
            else max(0, min(count - 18, int(count * 0.48) - 1))
        )
        frames = read_frames(
            manifest.parent / row["file"], start * 4, 18 * 4, native=True, max_edge=1024
        )
        raw = gpu(np.array(frames)).reshape(18, 4, 576, 1024, 3)
        with torch.autocast("cuda", torch.bfloat16):
            z = (
                dc.codec.encode_blocks(raw.permute(0, 1, 4, 2, 3).float() / 255)[0][
                    :, 0
                ]
                .contiguous()
                .bfloat16()
                .float()
            )
            hist = (
                dc.codec.decode_blocks(z[:-1, None])[0]
                .float()
                .clamp(0, 1)
                .mul(255)
                .round()
                .byte()
                .permute(0, 1, 3, 4, 2)
            )
        codes = packets(region, hist, raw[1:]).float()
        for j in range(17):
            receiver = Receiver(region, head, dc, z[j], hist[j].cpu().numpy(), codes[j])
            coarse = receiver.grid(codes[j], (0, 0, 64, 36))[0]
            source = raw[j + 1]
            metric = (source[1:].float() - source[:-1].float()).abs().mean((0, 3))
            mass = (
                F.avg_pool2d(metric[None, None], 16).flatten().cpu().numpy().astype("d")
                + 0.0001
            )
            if spec:
                panels[which].append(len(data))
            data.append(
                dict(
                    packet=codes[j].cpu().numpy(),
                    scene=NativeDetailHead.scene_tokens(
                        coarse[None], z[j : j + 1, ..., -256:], dc.codec.basis
                    )[0]
                    .half()
                    .cpu()
                    .numpy(),
                    z=coarse.half().cpu().numpy(),
                    hist=z[j, ..., -256:].half().cpu().numpy(),
                    original=source.cpu().numpy(),
                    mass=mass / mass.sum(),
                )
            )
        if len(data) % 170 == 0:
            print("prepared", len(data), flush=True)
    return data, panels, specs


def draw(data, ids, rng):
    # Views are 16-pixel aligned; supervise the central 96 pixels with a native context margin.
    crops = [[], [], []]
    origins = []
    for i in ids:
        item = data[i]
        site = rng.choice(2304, p=0.85 * item["mass"] + 0.15 / 2304)
        h, w = item["hist"].shape[:2]
        y = np.clip(site // w - 5 + rng.integers(-2, 3), 0, h - 12)
        x = np.clip(site % w - 5 + rng.integers(-2, 3), 0, w - 12)
        origins.append((x, y))
        crops[0].append(item["z"][y : y + 12, x : x + 12])
        crops[1].append(item["hist"][y : y + 12, x : x + 12])
        crops[2].append(
            item["original"][:, 16 * y : 16 * (y + 12), 16 * x : 16 * (x + 12)]
        )
    z, h, t = [gpu(np.stack(c)).float() for c in crops]
    return z, h, t.permute(0, 1, 4, 2, 3) / 255, gpu(np.array(origins)).float()


def generate(net, z, h, basis, data, ids, origin, noise):
    if isinstance(net, NativeDetailHead):
        packet = gpu(np.stack([data[i]["packet"] for i in ids])).float()
        scene = gpu(np.stack([data[i]["scene"] for i in ids])).float()
        return net(z, h, basis, packet, scene, origin, noise)
    return net(z, h, basis) if net is not None else z


@torch.inference_mode()
def evaluate(net, data, ix, specs, dc, dest, all_data=False, seed=257, sample_fn=None):
    dest.mkdir(exist_ok=True)
    panel_index = {b: i for i, batch in enumerate(ix) for b in batch}
    chosen = list(range(len(data))) if all_data else sorted(panel_index)
    images = [{k: [] for k in ("frames", "initial", "original", "codec")} for _ in ix]
    summed = {}
    rows = [{} for _ in ix]
    for k in chosen:
        sample = data[k]
        pid = panel_index.get(k)
        z = gpu(sample["z"])[None].float()
        h = gpu(sample["hist"])[None].float()
        target = gpu(sample["original"]).permute(0, 3, 1, 2).float() / 255
        noise = gpu(
            np.random.default_rng(seed + k // 17).standard_normal((1, 32)).astype("f")
        )
        with torch.autocast("cuda", torch.bfloat16):
            pred = (
                generate(net, z, h, dc.codec.basis, data, [k], z.new_zeros(1, 2), noise)
                if sample_fn is None
                else sample_fn(z, h, sample, seed + k)
            )
            truth = dc.codec.encode_blocks(target[None])[0][:, 0]
        mask = target.mean(1).diff(dim=0).abs() >= 5 / 255
        summed["motion_pixels"] = summed.get("motion_pixels", 0) + int(mask.sum())
        summed["pixels"] = summed.get("pixels", 0) + target.numel() // 3
        if pid is not None:
            x, y, r, b = [
                round(v * unit)
                for v, unit in zip(specs[pid]["relative_box"], (1024, 576, 1024, 576))
            ]
            cropped = mask[:, y:b, x:r]
            row = rows[pid]
            row["hand_pixels"] = row.get("hand_pixels", 0) + int(cropped.sum())
            images[pid]["original"].append(rgba(target)[:, y:b, x:r])
        for key, grid in [("frames", pred), ("initial", z), ("codec", truth)]:
            rgb = dc.decode(grid)
            err = (rgb - target).square().mean(1)
            summed[key + "_sse"] = (
                summed.get(key + "_sse", 0) + err.double().sum().item()
            )
            summed[key + "_motion_sse"] = (
                summed.get(key + "_motion_sse", 0) + err[1:][mask].double().sum().item()
            )
            if pid is not None:
                row[key + "_sse"] = (
                    row.get(key + "_sse", 0)
                    + err[1:, y:b, x:r][cropped].double().sum().item()
                )
                images[pid][key].append(rgba(rgb)[:, y:b, x:r])
    for i, frames in enumerate(images):
        np.savez_compressed(
            dest / f"clip-{i}.npz", **{k: np.concatenate(v) for k, v in frames.items()}
        )
    pooled = {
        k: -10
        * math.log10(
            sum(row[k + "_sse"] for row in rows)
            / sum(row["hand_pixels"] for row in rows)
        )
        for k in ("initial", "frames", "codec")
    }
    result = dict(blocks=len(chosen), panel=rows, hand_db=pooled, scene=summed)
    (dest / "scores.json").write_text(json.dumps(result))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "manifest", "weights", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("--steps", type=int, default=4096)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--small", action="store_true")
    p.add_argument("--no-match", action="store_true")
    p.add_argument("--init", type=Path)
    p.add_argument("--lr", type=float, default=0.0006, help="peak rate after warmup")
    p.add_argument("--order-seed", type=int, default=791)
    p.add_argument("--normalize-output", action="store_true")
    p.add_argument("--detail", action="store_true")
    p.add_argument("--adversarial", type=float, default=0.0)
    p.add_argument("--edge-radius", type=int, choices=(0, 4))
    p.add_argument(
        "--packet-read", choices=("raw", "standard", "spatial"), default="raw"
    )
    a = p.parse_args()
    if a.lr <= 0:
        p.error("expected a positive learning rate")
    if a.adversarial and not a.detail:
        p.error("--adversarial requires --detail")
    if a.packet_read != "raw" and not a.detail:
        p.error("--packet-read standard or spatial requires --detail")
    if a.normalize_output and not a.detail:
        p.error("--normalize-output requires --detail")
    a.out.mkdir()
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.manual_seed(3807)
    dc = DisplayCodec(a.root.parent / "cache/decoder.pt", "cuda")
    dc.refine.requires_grad_(False)
    data, index, specs = prepare(a.root, a.manifest, a.weights, dc, not a.small)
    net = (
        NativeDetailHead(a.packet_read, a.normalize_output)
        if a.detail
        else NativeTextureHead(not a.no_match)
    ).cuda()
    if a.packet_read != "raw":
        packets_in = gpu(np.stack([d["packet"] for d in data])).float()
        net.packet_mean.copy_(packets_in.mean(0))
        net.packet_std.copy_(packets_in.std(0).clamp_min(0.01))
        energy = packets_in.square().sum(0)
        print(
            "packet header squared-norm share",
            float(energy[:4].sum() / energy.sum()),
            flush=True,
        )
    critic = VideoPatchCritic().cuda() if a.adversarial else None
    critic_opt = (
        torch.optim.AdamW(
            critic.parameters(), lr=0.00025, betas=(0.0, 0.99), fused=True
        )
        if critic is not None
        else None
    )
    start_step = 0
    if a.init:
        checkpoint = torch.load(a.init, weights_only=True, map_location="cpu")
        net.load_state_dict(checkpoint["model"])
        start_step = checkpoint["step"]
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=0.001, fused=True)
    noise_rng = torch.Generator(device="cuda").manual_seed(1054)
    rng = np.random.default_rng(a.order_seed)
    import swanlab

    swanlab.init(
        project="shiyan-video",
        name=f"native-texture-{len(data)}-"
        + (
            f"detail-adv{a.adversarial}"
            + ("-" + a.packet_read if a.packet_read != "raw" else "")
            + ("-norm" if a.normalize_output else "")
            + (f"-edges{a.edge_radius}" if a.edge_radius is not None else "")
            if a.detail
            else "conv"
            if a.no_match
            else "match"
        )
        + (f"-from{start_step}-lr{a.lr:g}" if a.init else ""),
        mode="online",
        on_online_error="raise",
        config=dict(
            steps=a.steps,
            start_step=start_step,
            peak_lr=a.lr,
            order_seed=a.order_seed,
            blocks=len(data),
            packet_values=2048,
            batch=a.batch,
            matching=not a.detail and not a.no_match,
            synthesis_parameters=sum(p.numel() for p in net.parameters()),
            adversarial=a.adversarial,
            edge_radius=a.edge_radius,
            packet_read=a.packet_read,
            normalize_output=a.normalize_output,
        ),
    )
    order = []
    count = 0
    start = time.monotonic()
    for step in range(1, a.steps + 1):
        if not order:
            order = list(
                np.array_split(
                    rng.permutation(len(data)), math.ceil(len(data) / a.batch)
                )
            )[::-1]
        ids = order.pop()
        z, h, t, origin = draw(data, ids, rng)
        noise = torch.randn(len(ids), 32, device=z.device, generator=noise_rng)
        with torch.autocast("cuda", torch.bfloat16):
            grid = generate(net, z, h, dc.codec.basis, data, ids, origin, noise)
            rgb = dc.decode(grid).reshape_as(t)
        err = (rgb - t).square().mean(2)[:, :, 48:-48, 48:-48]
        motion = t.mean(2).diff(dim=1).abs()[:, :, 48:-48, 48:-48] >= 5 / 255
        loss = (err[:, 1:] * motion).sum() / motion.sum().clamp_min(
            1
        ) + 0.2 * err.mean()
        lr = (
            a.lr
            * min(1, step / 64)
            * (0.12 + 0.44 * (1 + math.cos(math.pi * step / a.steps)))
        )
        metrics = {}
        if a.edge_radius is not None:
            moving = (err[:, 1:] * motion).sum() / motion.sum().clamp_min(1)
            aligned, edges = edge_loss(rgb, t, a.edge_radius)
            loss = 0.25 * moving + 0.75 * aligned + 0.65 * edges + 0.2 * err.mean()
            if step % 32 == 0:
                metrics = {
                    "train/aligned_motion_mse": aligned.item(),
                    "train/signed_edge_mse": edges.item(),
                }
        if critic is not None:
            critic.requires_grad_(True)
            critic_opt.param_groups[0]["lr"] = lr * (0.00025 / 0.0006)
            critic_opt.zero_grad(set_to_none=True)
            with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
                truth = dc.codec.encode_blocks(t)[0][:, 0]
                real = dc.decode(truth).reshape_as(t)[:, :, :, 48:-48, 48:-48]
            fake = rgb[:, :, :, 48:-48, 48:-48]
            with torch.autocast("cuda", torch.bfloat16):
                real_logits = critic(real)
                fake_logits = critic(fake.detach())
                dloss = (
                    F.relu(1.0 - real_logits).mean() + F.relu(1.0 + fake_logits).mean()
                )
            dloss.backward()
            critic_opt.step()
            critic.requires_grad_(False)
            with torch.autocast("cuda", torch.bfloat16):
                adv = -critic(fake).mean()
            loss = loss + a.adversarial * min(1.0, step / 256) * adv
            if step % 32 == 0:
                metrics = {
                    "train/critic_loss": dloss.item(),
                    "train/generator_adversarial": adv.item(),
                }
        opt.param_groups[0]["lr"] = lr
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1)
        opt.step()
        count += len(ids)
        if step % 32 == 0:
            swanlab.log(
                {
                    "train/loss": loss.item(),
                    "train/epoch": count / len(data),
                    "train/lr": lr,
                    "train/blocks_per_sec": count / (time.monotonic() - start),
                    **metrics,
                },
                step=start_step + step,
            )
        if step in (128, 512, 2048, 4096, a.steps):
            dest = a.out / f"step-{start_step + step}"
            res = evaluate(net, data, index, specs, dc, dest, step == a.steps)
            torch.save(
                dict(
                    model=net.state_dict(),
                    matching=not a.detail and not a.no_match,
                    detail=a.detail,
                    adversarial=a.adversarial,
                    packet_read=a.packet_read,
                    normalize_output=a.normalize_output,
                    step=start_step + step,
                ),
                dest / "weights.pt",
            )
            scores = res["hand_db"]
            scene = res["scene"]
            mdb = -10 * math.log10(scene["frames_motion_sse"] / scene["motion_pixels"])
            swanlab.log(
                {
                    "train/hand_motion_psnr": scores["frames"],
                    "train/paired_base_hand_psnr": scores["initial"],
                    "train/full_corpus_motion_psnr"
                    if step == a.steps
                    else "train/panel_scene_motion_psnr": mdb,
                },
                step=start_step + step,
            )
            print("score", start_step + step, res["blocks"], scores, mdb, flush=True)
            if step == a.steps and a.detail:
                evaluate(
                    net, data, index, specs, dc, a.out / "alternate-seed", seed=3821
                )
    swanlab.finish()


if __name__ == "__main__":
    main()
