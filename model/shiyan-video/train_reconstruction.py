"""Full-length visual-only reconstruction using marked, continuous recording spans."""

import av
from shiyan_video.reconstruction import RegionalFC2048, OverlapRepair, temporal_l1
from torch.utils.checkpoint import checkpoint as recompute
import argparse
from contextlib import nullcontext
import itertools
import math
import json
import os
from pathlib import Path
import random
import time
from types import MethodType

import torch
from torch import distributed as dist, nn
from torch.nn import functional as F

TEMPORAL_WEIGHT = 0.25
from pretrain_visual import device_frames, read_frames
from shiyan_video.model import Config, DetailVideoCodec, FlowVisualHead, FRAMES, SpatialMemory

LENGTH = 128
CHUNK = 4
PROJECTION_CHUNK = 24


def write_video(path, clips):
    data = (
        (torch.cat(clips, dim=-1).clamp(0, 1).float().permute(0, 2, 3, 1) * 255).round().byte().cpu().numpy()
    )
    with av.open(str(path), "w") as media:
        stream = media.add_stream("libx264", rate=24)
        stream.width, stream.height, stream.pix_fmt = data.shape[2], data.shape[1], "yuv420p"
        for image in data:
            media.mux(stream.encode(av.VideoFrame.from_ndarray(image, format="rgb24")))
        media.mux(stream.encode())


def db(mse):
    import math

    return -10 * math.log10(max(1e-12, mse))


def emit(**row):
    print(json.dumps(row), flush=True)


def motion_region_errors(mask, target, compressed, direct):
    """Accumulate RGB pixel error on frames 2–4, at positions selected by true frame changes."""
    moving = mask.sum(dtype=torch.float64)
    sums = [moving, moving.new_tensor(mask.numel()) - moving]
    for images in (compressed, direct):
        error = (images.float().clamp(0, 1) - target).unflatten(0, (-1, FRAMES))[:, 1:]
        squared = error.square().mean(dim=2)
        sums.extend(((squared * mask).sum(dtype=torch.float64),
                     (squared * ~mask).sum(dtype=torch.float64)))
    return torch.stack(sums)


def motion_region_metrics(sums):
    moving, static, comp_move, comp_static, direct_move, direct_static = sums.tolist()
    return {
        "moving_pixels": int(moving),
        "static_pixels": int(static),
        "moving_psnr": db(comp_move / moving) if moving else None,
        "static_psnr": db(comp_static / static) if static else None,
        "codec_moving_psnr": db(direct_move / moving) if moving else None,
        "codec_static_psnr": db(direct_static / static) if static else None,
    }


def packs(rows, seed, multiple):
    order = list(range(len(rows)))
    random.Random(seed).shuffle(order)
    stream = [(row, index) for row in order for index in range(rows[row]["used_frames"] // FRAMES)]
    width = LENGTH * multiple
    missing = (-len(stream)) % width
    assert len(stream) > LENGTH
    packed = stream + list(itertools.islice(itertools.cycle(stream), missing))
    return [packed[i : i + LENGTH] for i in range(0, len(packed), LENGTH)], len(stream), missing


def spans(pack):
    first = 0
    while first < len(pack):
        row, start = pack[first]
        count = 1
        while first + count < len(pack) and pack[first + count] == (row, start + count):
            count += 1
        yield row, start, count
        first += count


def shared_history_read(attention, features, memory, *, before=None, reference_mask=None):
    """Same attention, sharing a single K/V copy across queries in a visual batch."""
    batch, rows, cols, _ = features.shape
    locations = rows * cols
    q = attention.query(features).reshape(1, batch * locations, 4, 64).transpose(1, 2)
    allowed = memory.positions[None, :] < before[:, None]
    if reference_mask is not None:
        allowed = allowed & ((memory.positions[None, :] >= 0) | reference_mask[:, None])
    result = F.scaled_dot_product_attention(
        q, memory.keys, memory.values, attn_mask=allowed.repeat_interleave(locations, dim=0)[None, None]
    )
    return attention.output(result.transpose(1, 2).reshape(batch, rows, cols, 256))


def load_modules(checkpoint, device):
    from dataclasses import replace

    initial = torch.load(checkpoint, mmap=True, weights_only=True, map_location="cpu")
    base = Config.from_checkpoint(initial["config"])
    cfg = replace(
        base,
        flow_previous_grid=True,
        flow_spatial_attention=True,
        flow_cnn_spatial_layer=0,
        flow_seed_velocity=True,
        flow_frame_deltas=True,
    )
    codec = DetailVideoCodec(cfg)
    codec.load_state_dict(
        {key.removeprefix("video."): v for key, v in initial["model"].items() if key.startswith("video.")}
    )
    module = nn.Module()
    module.flow = FlowVisualHead(cfg).to(memory_format=torch.channels_last)
    module.compressor = RegionalFC2048()
    module.repair = OverlapRepair(codec.frame_width)
    attention = module.flow.condition.spatial_attention
    attention.forward = MethodType(shared_history_read, attention)
    return codec.to(device).eval().requires_grad_(False), module.to(device)


def average_grads(module, world):
    packet, size = [], 0

    def send(values):
        flat = torch.cat([g.reshape(-1) for g in values])
        dist.all_reduce(flat)
        flat.div_(world)
        for target, part in zip(values, flat.split([g.numel() for g in values]), strict=True):
            target.copy_(part.view(target.shape))

    for p in module.parameters():
        if p.grad is None:
            p.grad = torch.zeros_like(p)
        packet.append(p.grad)
        size += p.numel()
        if size >= 4000000:
            send(packet)
            packet, size = [], 0
    if packet:
        send(packet)


def main(args, rank, world):
    torch.manual_seed(230)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda", rank)
    amp = lambda: torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False)
    codec, module = load_modules(args.checkpoint, device)
    torch.cuda.manual_seed(1337 + rank)
    flow = module.flow
    attention = flow.condition.spatial_attention
    saved = torch.load(args.init, mmap=True, weights_only=True, map_location="cpu")
    if saved["input_width"] != 2048 or saved["pack_length"] != LENGTH:
        raise ValueError("expected width 2048 and pack length 128")
    basis = saved.get("frame_basis")
    if args.frame_basis:
        if basis is not None:
            raise ValueError("checkpoint already contains a frame basis")
        basis = torch.load(args.frame_basis, weights_only=True, map_location="cpu")
    if basis is not None:
        from shiyan_video.spatial_codec import FrameSpatialCodec
        codec = FrameSpatialCodec(basis).to(device).eval()
    if saved.get("motion_token", False):
        args.motion_token = True
        args.history_token = True
    if saved.get("motion_keyframe", False):
        args.motion_keyframe = True
    if args.motion_token and basis is None:
        raise ValueError("the motion token requires a fitted spatial frame basis")
    weights = dict(saved["model"])
    if "flow.skip_adjust" in weights:
        if args.seed_weights is None:
            raise ValueError("supply --seed-weights to import the old velocity head")
        weights["flow.seed_velocity.skip_adjust"] = weights.pop("flow.skip_adjust")
        weights["flow.seed_velocity.seed_weights"] = torch.load(
            args.seed_weights, weights_only=True, map_location="cpu"
        )
    expanded = "flow.space_time.out.weight" in weights
    if expanded or args.capacity_pilot == "large":
        from shiyan_video.capacity_head import attach

        if expanded and args.capacity_pilot != "large":
            raise ValueError("this checkpoint requires --capacity-pilot large")
        if expanded:
            attach(flow)
    motion_checkpoint = "flow.motion_condition.regions.weight" in weights
    if motion_checkpoint and not args.motion400:
        raise ValueError("this checkpoint requires --motion400")
    def expand_motion_model():
        from shiyan_video.motion_decoder import GridDetailDecoder, MotionCondition
        flow.motion_condition = MotionCondition(codec.basis, context_channels=flow.noise.out_features).to(device)
        module.repair.grid_detail = GridDetailDecoder().to(device)
    if motion_checkpoint:
        expand_motion_model()
    observer_checkpoint = "flow.observation_gain" in weights
    if observer_checkpoint and not args.history_token:
        raise ValueError("this checkpoint requires --history-token")
    if observer_checkpoint:
        flow.observation_gain = nn.Parameter(torch.full((flow.channels,), -1.38629436, device=device))
    module.load_state_dict(weights, strict=True)
    if args.history_token and not observer_checkpoint:
        flow.observation_gain = nn.Parameter(torch.full((flow.channels,), -1.38629436, device=device))
    if args.motion400 and not motion_checkpoint:
        expand_motion_model()
    if args.frame_basis:
        for last in (module.repair.combine[-1], module.repair.grid_detail.features[-2]):
            nn.init.zeros_(last.weight)
            nn.init.zeros_(last.bias)
    if args.capacity_pilot == "large" and not expanded:
        attach(flow)
    if args.capacity_pilot:
        module.compressor.eval().requires_grad_(False)
        emit(event="head_size", arm=args.capacity_pilot, parameters=sum(p.numel() for p in flow.parameters()))
    module.repair.eval().requires_grad_(False)
    groups = [dict(params=[p for p in module.parameters() if p.requires_grad], multiplier=1.0)]
    if args.motion400:
        module.repair.train().requires_grad_(True)
        new_ids = {id(p) for m in (flow.motion_condition, module.repair) for p in m.parameters()}
        groups = [
            dict(params=[p for p in module.parameters() if id(p) not in new_ids and p.requires_grad], multiplier=1.0),
            dict(params=flow.motion_condition.parameters(), multiplier=5.0),
            dict(params=module.repair.parameters(), multiplier=3.0),
        ]
        if rank == 0:
            emit(event="head_size", parameters=sum(p.numel() for p in flow.parameters()),
                 codec_encoder_decoder=sum(p.numel() for p in codec.parameters()),
                 trainable_decoder_refinement=sum(p.numel() for p in module.repair.parameters()))
    optimizer = torch.optim.AdamW(groups, lr=3e-5, fused=True)
    checkpoint_step = saved["step"]
    del weights
    torch.cuda.manual_seed(1819 + rank)
    del saved
    manifest = json.loads(args.manifest.read_text())
    packets = {}
    evaluated_packets = set()
    if args.evaluate_adaptive_packets:
        from shiyan_video.adaptive_packet import AdaptiveObservation, PacketBatch

        bundle = torch.load(args.evaluate_adaptive_packets, weights_only=True, map_location="cpu")
        packets = bundle["packets"]
        packet_basis = bundle["basis"].float().to(device)
        if not args.motion_token or packet_basis.shape != (1024, 32):
            raise ValueError("adaptive packet evaluation requires a motion-token checkpoint and a 1024 by 32 basis")
        expected_packets = {
            (spec["file"], spec["first_frame"] + FRAMES*j)
            for spec in json.loads(args.evaluate_hand_panels.read_text()) for j in range(72 // FRAMES)
        }
        if not expected_packets or {(name, t) for name, blocks in packets.items() for t in blocks} != expected_packets:
            raise ValueError("packets must cover exactly the 72 frames of every requested panel")

    def read_motion(prev, older, target, pixels, first_keyframe, overrides):
        from shiyan_video.motion_token import MotionPacket, MotionObservation

        if overrides:
            rows = []
            for j in range(len(prev)):
                if j in overrides:
                    row = AdaptiveObservation(overrides[j], prev[j:j+1], codec, packet_basis)
                else:
                    row = read_motion(prev[j:j+1], older[j:j+1], target[j:j+1], pixels[j:j+1],
                                      first_keyframe and j == 0, {})
                rows.append(row)
            return PacketBatch(rows)
        layout = MotionPacket(prev, older, codec, first_keyframe=first_keyframe)
        return MotionObservation(layout.encode(target, pixels), layout)

    def encode_part(raw, warm):
        reference = device_frames(raw[:1]).expand(-1, FRAMES, -1, -1, -1)
        with torch.no_grad(), amp():
            ref = codec.encode_blocks(reference, None)[0][0]
            states = None
            grids = []
            for offset in range(0, len(raw), 24):
                grid, states = codec.encode_blocks(device_frames(raw[offset : offset + 24]), states)
                grids.append(grid[0].cpu())
        return ref, torch.cat(grids)[warm:], grids[0][0:1].to(device) if warm else None

    def run_pack(pack, rows, training, preview=None, calls=2):
        totals = torch.zeros(20 if args.evaluate_all else 14, device=device, dtype=torch.float64)
        sampled_frames = 0
        for row, first, count in spans(pack):
            warm = int(first > 0)
            source = args.manifest.parent / rows[row]["file"]
            raw = read_frames(
                source, (first - warm) * FRAMES, (count + warm) * FRAMES, native=True, max_edge=args.max_edge
            )
            ref, grids, warm_grid = encode_part(raw, warm)
            locations = grids.shape[1] * grids.shape[2]
            has_ref = bool(warm)
            cpu_parts = [(None, (ref,))]
            for start in range(0, count - 1, PROJECTION_CHUNK):
                cpu_parts.append((start, grids[start : min(start + PROJECTION_CHUNK, count - 1)]))

            def project_one(start, part):
                if start is None:
                    return attention.prepare(part)
                return attention.prepare(tuple(part.to(device).split(1)), video_start=start)

            stored = []
            with torch.no_grad(), amp():
                for start, part in cpu_parts:
                    projected = project_one(start, part)
                    stored.append(projected)
                keys = torch.cat([p.keys for p in stored], dim=2).detach().requires_grad_(training)
                values = torch.cat([p.values for p in stored], dim=2).detach().requires_grad_(training)
                positions = torch.cat([p.positions for p in stored])
                part_sizes = [p.positions.numel() for p in stored]
                del stored
            generator = torch.Generator(device=device).manual_seed(872 + row)
            previous_pixel = device_frames(raw[FRAMES - 1 : FRAMES])[0, 0] if warm else None
            previous_target = previous_pixel
            chunk = 2 if args.history_token else CHUNK
            for lo in range(0, count, chunk):
                hi = min(lo + chunk, count)
                with amp(), nullcontext() if training else torch.no_grad():
                    target = grids[lo:hi].to(device)
                    prev = (
                        grids[lo - 1 : hi - 1].to(device)
                        if lo
                        else torch.cat(
                            (
                                target[:1].new_zeros(target[:1].shape) if warm_grid is None else warm_grid,
                                target[:-1],
                            )
                        )
                    )
                    tail = codec.decoder_state_from_tail(prev)
                    if lo == 0 and warm_grid is None:
                        tail[0].zero_()
                    target_pixels = device_frames(raw[(lo + warm) * FRAMES : (hi + warm) * FRAMES])[0]
                    nkeys = hi * locations
                    # A detached leaf for this chunk's view avoids allocating full-length
                    # gradients on every backward. Accumulate one exact K/V adjoint.
                    k = keys[:, :, :nkeys].detach().requires_grad_(training)
                    v = values[:, :, :nkeys].detach().requires_grad_(training)
                    mem = SpatialMemory(k, v, positions[:nkeys])
                    pos = torch.arange(lo, hi, device=device)
                    ref_mask = (pos > 0) | has_ref
                    if not training:
                        torch.cuda.synchronize()
                        condition_start = time.perf_counter()
                    observation = None
                    condition_grid = target
                    if args.history_token:
                        from shiyan_video.history_coefficients import ObservedGrid, encode
                        if lo >= 2:
                            older_first = grids[lo-2:lo-1].to(device)
                        else:
                            older_first = prev[:1]
                        older = torch.cat((older_first, prev[:-1]))
                        with torch.no_grad(), torch.autocast("cuda", enabled=False):
                            if args.motion_token:
                                overrides = {}
                                if source.name in packets:
                                    for j in range(hi - lo):
                                        frame = (first + lo + j) * FRAMES
                                        if frame in packets[source.name]:
                                            overrides[j] = packets[source.name][frame]
                                            evaluated_packets.add((source.name, frame))
                                observation = read_motion(
                                    prev, older, target, target_pixels.unflatten(0, (-1, FRAMES)),
                                    args.motion_keyframe and lo == 0 and not warm, overrides,
                                )
                            else:
                                token = encode(target.float(), prev.float(), older.float())
                                observation = ObservedGrid(token, prev.float(), older.float())
                        condition_grid = observation.proxy
                    features = module.compressor(condition_grid)
                    context = flow.context(
                        features,
                        target.shape[1:3],
                        ref,
                        ref_mask,
                        previous=prev,
                        spatial_memory=mem,
                        spatial_before=pos,
                    )
                    frame_deltas = flow.frame_differences(features, target.shape[1:3])

                    if not training:
                        torch.cuda.synchronize()
                        totals[13] += time.perf_counter() - condition_start

                    def head(state, t):
                        return flow(
                            context,
                            state,
                            t,
                            spatial_memory=mem,
                            spatial_before=pos,
                            reference_mask=ref_mask,
                            frame_differences=frame_deltas,
                        )

                    def velocity_field(state, t, eps):
                        proposed = flow.seed_velocity(head(state, t), state, t, eps)
                        if observation is None:
                            return proposed
                        return observation.velocity(proposed, eps, flow.observation_gain.sigmoid())

                    if training:
                        draw = torch.rand(len(target), device=device)
                        t = ((draw - 0.25) / 0.75).clamp_min(0)
                        truth = target.float()
                        eps = torch.randn_like(truth) * flow.noise_std
                        z = torch.lerp(eps, truth, t[:, None, None, None])
                        velocity = velocity_field(z, t, eps)
                        fm = F.mse_loss(velocity, truth - eps)
                        pred = z + (1 - t[:, None, None, None]) * velocity
                    elif args.evaluate_observation_only:
                        pred = observation.proxy
                        fm = F.mse_loss(pred.float(), target.float())
                    else:
                        noise = (
                            torch.randn(target.shape, device=device, dtype=context.dtype, generator=generator)
                            * flow.noise_std
                        )
                        torch.cuda.synchronize()
                        timing = time.perf_counter()
                        eps = noise
                        for index in range(calls):
                            t = context.new_full((len(context),), index / calls, dtype=torch.float32)
                            noise = noise.float() + velocity_field(noise, t, eps) / calls
                        torch.cuda.synchronize()
                        totals[12] += time.perf_counter() - timing
                        pred = noise
                        fm = F.mse_loss(pred.float(), target.float())
                    pix = codec.decode_blocks(pred[:, None], tail)[0].flatten(0, 1).float()
                    grid = pred.permute(0, 3, 1, 2).reshape(-1, codec.frame_width, *pred.shape[1:3])
                    pix = (
                        recompute(module.repair, grid, pix, use_reentrant=False)
                        if training
                        else module.repair(grid, pix)
                    )
                    height, width = target_pixels.shape[-2:]
                    pix = pix[..., :height, :width]
                    px = F.l1_loss(pix, target_pixels)
                    if not training:
                        x = target_pixels.unflatten(0, (-1, 4)).mean(2).diff(dim=1)
                        y = pix.float().clamp(0, 1).unflatten(0, (-1, 4)).mean(2).diff(dim=1)
                        m = x.abs() >= 5 / 255
                        x, y = x[m], y[m]
                        totals[7:12] += torch.stack(
                            (y.abs().sum(), x.abs().sum(), (x * y).sum(), x.square().sum(), y.square().sum())
                        )
                    delta_loss = temporal_l1(pix, target_pixels, previous_pixel, previous_target)
                    previous_pixel, previous_target = pix[-1].detach(), target_pixels[-1]
                    if training:
                        totals[3] += (pix.detach().clamp(0, 1) - target_pixels).square().mean() * (hi - lo)
                    codec_objective = 0
                    if args.motion400 or not training:
                        direct = codec.decode_blocks(target[:, None], tail)[0].flatten(0, 1).float()
                        if args.motion400:
                            real_grid = target.permute(0, 3, 1, 2).reshape(-1, codec.frame_width, *target.shape[1:3])
                            direct = (recompute(module.repair, real_grid, direct, use_reentrant=False)
                                      if training else module.repair(real_grid, direct))
                        direct = direct[..., :height, :width]
                        if args.motion400 and training:
                            with torch.no_grad():
                                prev_gt = (target_pixels[:1] if lo == 0 and not warm else
                                           device_frames(raw[(lo + warm) * FRAMES - 1:(lo + warm) * FRAMES])[0])
                                change = (target_pixels - torch.cat((prev_gt, target_pixels[:-1]))).abs().mean(1, keepdim=True)
                                weights_px = 0.5 + 0.5 * (change / change.mean((-2, -1), keepdim=True).clamp_min(0.002)).clamp_max(24)
                                weights_px = weights_px / weights_px.mean()
                            codec_objective = ((direct - target_pixels).abs() * weights_px).mean()
                            totals[4] += (direct.detach().clamp(0, 1) - target_pixels).square().mean() * (hi - lo)
                            px = ((pix - target_pixels).abs() * weights_px).mean()
                    if not training:
                        totals[3] += (pix.clamp(0, 1) - target_pixels).square().mean() * (hi - lo)
                        totals[4] += (direct.clamp(0, 1) - target_pixels).square().mean() * (hi - lo)
                        if args.evaluate_all:
                            totals[14:] += motion_region_errors(m, target_pixels, pix, direct)
                        if (
                            preview is not None
                            and (row, first) == preview[0]
                            and lo >= preview[2]
                            and sampled_frames < 72
                        ):
                            preview[1].append((target_pixels.cpu(), direct.cpu(), pix.cpu()))
                            sampled_frames += len(pix)
                if training:
                    ((px + fm + TEMPORAL_WEIGHT * delta_loss + codec_objective) * (hi - lo) / LENGTH).backward()
                    with torch.no_grad():
                        if keys.grad is None:
                            keys.grad = torch.zeros_like(keys)
                            values.grad = torch.zeros_like(values)
                        keys.grad[:, :, :nkeys].add_(k.grad)
                        values.grad[:, :, :nkeys].add_(v.grad)
                totals[0] += px.detach() * (hi - lo)
                totals[1] += fm.detach() * (hi - lo)
                totals[2] += hi - lo
                totals[5] += delta_loss.detach() * (hi - lo)
            if training:
                offset = 0
                for (start, part), length in zip(cpu_parts, part_sizes, strict=True):
                    with amp():
                        projected = project_one(start, part)
                    torch.autograd.backward(
                        (projected.keys, projected.values),
                        (
                            keys.grad[:, :, offset : offset + length],
                            values.grad[:, :, offset : offset + length],
                        ),
                    )
                    offset += length
        assert int(totals[2].item()) == len(pack)
        return totals

    def evaluate(step, counts):
        for i, calls in enumerate(counts):
            if i % world != rank:
                continue
            for split, ids in (("validation", (0, 4, 8)), ("train", (0, 64, 128))):
                checks = packs(manifest[split], 902, 1)[0]
                acc = torch.zeros(14, device=device, dtype=torch.float64)
                for idx in ids:
                    check = checks[idx]
                    row, first, n = max(spans(check), key=lambda v: v[2])
                    frames = []
                    hand = args.hand_reference and split == "train" and idx == 0 and calls == 4
                    preview = (
                        [(row, first), frames, max(0, ((n - 18) // 2 // CHUNK) * CHUNK)]
                        if (step == args.steps and idx == 0) or hand
                        else None
                    )
                    val = run_pack(check, manifest[split], False, preview, calls=calls)
                    acc += val
                    if frames and hand:
                        from hand_reference import score_hand
                        spec = json.loads(args.hand_reference.read_text())
                        scores = score_hand(spec, args.manifest.parent / manifest[split][row]["file"],
                                            (first + preview[2])*FRAMES,
                                            tuple(torch.cat(parts)[:72] for parts in zip(*frames, strict=True)),
                                            args.output / f"train-hand-{step}")
                        emit(event="native_hand", step=step, **scores)
                    if frames and step == args.steps:
                        write_video(
                            args.output / f"{split}-{step}-{calls}.mp4",
                            tuple(torch.cat(parts)[:72] for parts in zip(*frames, strict=True)),
                        )
                emit(
                    event="aggregate",
                    step=step,
                    mode=f"n{calls}",
                    split=split,
                    compressed_db=db(float(acc[3] / acc[2])),
                    codec_db=db(float(acc[4] / acc[2])),
                    temporal_l1=float(acc[5] / acc[2]),
                    amp=float(acc[7] / acc[8]),
                    cos=float(acc[9] / (acc[10] * acc[11]).sqrt()),
                    head_ms=float(1000 * acc[12] / acc[2]),
                    condition_and_sampling_ms=float(1000 * (acc[12] + acc[13]) / acc[2]),
                )

    step = 0
    start = time.monotonic()
    initial, unique, padding = packs(manifest["train"], 771, world)
    steps_per_epoch = len(initial) // world
    if rank == 0:
        emit(
            event="config",
            stage="packed",
            ranks=world,
            length=LENGTH,
            max_edge=args.max_edge,
            epochs=args.steps / steps_per_epoch,
            blocks_per_update=LENGTH * world,
            unique_tokens_per_epoch=unique,
            repeated_fill_tokens=padding,
            steps_per_epoch=steps_per_epoch,
            loss_on_all_tokens=True,
            compressor="regional_fc",
            width=2048,
            max_steps=args.steps,
            temporal_weight=TEMPORAL_WEIGHT,
            history="all preceding visual grids in the same recording span of the pack",
            sample_steps=2,
        )
    if args.evaluate_hand_panels:
        from hand_reference import score_hand

        module.eval()
        rows = manifest["train"]
        checks = packs(rows, 902, 1)[0]
        for number, spec in enumerate(json.loads(args.evaluate_hand_panels.read_text())):
            if number % world != rank:
                continue
            idx = spec["pack"]
            check = checks[idx]
            row, first, n = max(spans(check), key=lambda v: v[2])
            offset = max(0, ((n - 18) // 2 // CHUNK) * CHUNK)
            frames = []
            with torch.no_grad():
                run_pack(check, rows, False, [(row, first), frames, offset], calls=4)
            images = tuple(torch.cat(parts)[:72] for parts in zip(*frames, strict=True))
            scores = score_hand(spec, args.manifest.parent / rows[row]["file"], (first + offset) * FRAMES,
                                images, args.output / f"train-{idx}")
            emit(event="train_hand_panel", step=checkpoint_step, pack=idx,
                 observation_only=args.evaluate_observation_only, **scores)
        if args.evaluate_adaptive_packets:
            gathered = [None] * world
            dist.all_gather_object(gathered, evaluated_packets)
            seen = set().union(*gathered)
            if seen != expected_packets:
                raise ValueError(f"evaluated {len(seen)} of {len(expected_packets)} adaptive packets")
            if rank == 0:
                emit(event="matched_packets", blocks=len(seen), bytes_per_block=4096)
        return
    if args.evaluate_all:
        module.eval()
        for split in ("validation", "train"):
            checks, unique, padding = packs(manifest[split], 902, 1)
            if padding:
                checks[-1] = checks[-1][:-padding]
            for calls in args.evaluate_calls:
                acc = torch.zeros(20, device=device, dtype=torch.float64)
                for i in range(rank, len(checks), world):
                    with torch.no_grad():
                        acc += run_pack(checks[i], manifest[split], False, calls=calls)
                dist.all_reduce(acc)
                assert int(acc[2]) == unique
                if rank == 0:
                    emit(
                        event="full_split",
                        step=checkpoint_step,
                        split=split,
                        calls=calls,
                        blocks=int(acc[2]),
                        psnr=db(float(acc[3] / acc[2])),
                        codec_psnr=db(float(acc[4] / acc[2])),
                        **motion_region_metrics(acc[14:]),
                        temporal_l1=float(acc[5] / acc[2]),
                        amp=float(acc[7] / acc[8]),
                        cos=float(acc[9] / (acc[10] * acc[11]).sqrt()),
                        head_ms=float(1000 * acc[12] / acc[2]),
                        condition_and_sampling_ms=float(1000 * (acc[12] + acc[13]) / acc[2]),
                    )

        return
    dist.barrier()
    for epoch in range((args.steps + steps_per_epoch - 1) // steps_per_epoch):
        data, _, _ = packs(manifest["train"], (8431 if args.capacity_pilot else 9013) + epoch, world)
        for pack in data[rank::world]:
            step += 1
            optimizer.zero_grad(set_to_none=True)
            lr = (
                3e-5
                * min(step / 20, 1.0)
                * (0.1 + 0.9 * (1 + math.cos(math.pi * max(0, step - 20) / max(1, args.steps - 20))) / 2)
            )
            for group in optimizer.param_groups:
                group["lr"] = lr * group.get("multiplier", 1.0)
            totals = run_pack(pack, manifest["train"], True)
            if world > 1:
                average_grads(flow, world)
                average_grads(module.compressor, world)
                if args.motion400:
                    average_grads(module.repair, world)
            torch.nn.utils.clip_grad_norm_(module.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            dist.all_reduce(totals)
            if rank == 0:
                emit(
                    event="train",
                    stage="packed",
                    step=step,
                    epoch=step / steps_per_epoch,
                    pixel_l1=(totals[0] / totals[2]).item(),
                    flow_loss=(totals[1] / totals[2]).item(),
                    temporal_l1=(totals[5] / totals[2]).item(),
                    psnr=db(float(totals[3] / totals[2])),
                    lr=optimizer.param_groups[0]["lr"],
                    **(dict(detail_lr=optimizer.param_groups[1]["lr"], decoder_lr=optimizer.param_groups[2]["lr"],
                            codec_db=db(float(totals[4] / totals[2]))) if args.motion400 else {}),
                    supervised_tokens=int(totals[2].item()),
                    seconds=time.monotonic() - start,
                    peak_reserved_mib=int(torch.cuda.max_memory_reserved() // 2**20),
                )
            if step % 64 == 0 or step == args.steps:
                evaluate(step, (1, 2, 4, 8))
            if step % 64 == 0 or step == args.steps:
                state = (torch.get_rng_state(), torch.cuda.get_rng_state(device))
                states = [None] * world
                dist.all_gather_object(states, state)
                if rank == 0:
                    checkpoint = args.output / f"checkpoint-{step}.pt"
                    pending = checkpoint.with_suffix(".tmp")
                    torch.save(
                        dict(
                            step=step,
                            model=module.state_dict(),
                            optimizer=optimizer.state_dict(),
                            random=states,
                            motion_token=args.motion_token,
                            motion_keyframe=args.motion_keyframe,
                            frame_basis=basis,
                            history_token=args.history_token,
                            motion400=args.motion400,
                            max_edge=args.max_edge,
                            input_width=2048,
                            pack_length=LENGTH,
                        ),
                        pending,
                    )
                    pending.replace(checkpoint)
                dist.barrier()
                if step == args.steps:
                    break
    if rank == 0:
        emit(event="done", stage="packed", step=step, seconds=time.monotonic() - start)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("manifest", type=Path)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--steps", type=int, default=512)
    p.add_argument("--init", required=True, type=Path, help="initial reconstruction checkpoint")
    p.add_argument("--seed-weights", type=Path, help="seed branch to import with an older velocity head")
    p.add_argument("--evaluate-all", action="store_true", help="score --init on both complete splits")
    p.add_argument("--evaluate-calls", type=int, nargs="+", choices=(1, 2, 4, 8),
                   default=(1, 2, 4, 8), help="sampling steps for full-split evaluation")
    p.add_argument("--capacity-pilot", choices=("control", "large"), help="freeze the compressor for the matched visual-head comparison")
    p.add_argument("--max-edge", type=int, default=1024, help="limit the longer input edge in training and evaluation, preserving aspect ratio")
    p.add_argument("--motion400", action="store_true", help="jointly train the expanded space-time visual head and RGB decoder refinement")
    p.add_argument("--hand-reference", type=Path, help="fixed training hand ROI and source-frame alignment for native RGB evaluation")
    p.add_argument("--history-token", action="store_true", help="use 2048 continuous residual measurements with a data-consistent flow readout")
    p.add_argument("--frame-basis", type=Path, help="start with an aligned independent-frame codec; embedded in saved checkpoints")
    p.add_argument("--evaluate-hand-panels", type=Path, help="evaluate fixed training crops against the original recording")
    p.add_argument("--evaluate-observation-only", action="store_true",
                   help="decode the measured grid with the checkpoint decoder, bypassing learned flow corrections")
    p.add_argument("--evaluate-adaptive-packets", type=Path,
                   help="evaluate independently encoded motion and local residual packets on the named hand clips")
    p.add_argument("--motion-token", action="store_true", help="reserve continuous token components for local displacement")
    p.add_argument("--motion-keyframe", action="store_true", help="encode the first block without a previous grid using intra-frame coefficients")
    a = p.parse_args()
    if a.motion_keyframe:
        a.motion_token = True
    if a.motion_token:
        a.history_token = True
    if (a.evaluate_observation_only or a.evaluate_adaptive_packets) and not (a.evaluate_hand_panels and a.history_token):
        p.error("observation ablations require --evaluate-hand-panels and --history-token")
    if a.frame_basis and not a.motion400:
        p.error("--frame-basis requires --motion400")
    if a.history_token and not a.motion400:
        p.error("--history-token requires --motion400")
    if a.motion400 and a.capacity_pilot:
        p.error("--motion400 and --capacity-pilot are separate experiments")
    if a.max_edge <= 0:
        p.error("--max-edge must be positive")
    rank = int(os.environ["LOCAL_RANK"])
    world = int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(rank)
    from datetime import timedelta

    dist.init_process_group("nccl", timeout=timedelta(minutes=25), device_id=torch.device("cuda", rank))
    try:
        if rank == 0:
            a.output.mkdir(parents=True, exist_ok=bool(a.evaluate_all or a.evaluate_hand_panels))
        dist.barrier()
        main(a, rank, world)
    finally:
        dist.destroy_process_group()
