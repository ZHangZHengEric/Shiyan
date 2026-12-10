"""Pretrain on fixed-length sequences of shuffled, marked video recordings."""

import argparse
import itertools
import json
import math
import os
import random
import shutil
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import swanlab
import torch
from torch import distributed as dist, nn
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel
from torch.utils.checkpoint import CheckpointPolicy, checkpoint, create_selective_checkpoint_contexts

from pretrain_visual import cached_frames, encode_blocks, epoch_windows, frame_tensor, move_frames, psnr, read_frames, save_preview, validation
from shiyan_video.model import Block, CodecState, Config, FRAMES, ShiyanVideo, VIDEO_MARKERS, VideoSpec, video_chunk_blocks

START, VIDEO, END = (token_id for _, token_id in VIDEO_MARKERS)


def pack_epoch(records, length, seed):
    """Retain one lookback token at each pack edge and fill the final pack."""
    order = list(range(len(records)))
    random.Random(seed).shuffle(order)
    stream = []
    for index in order:
        stream.extend(records[index].get("text_ids", ()))
        stream.extend((START, VIDEO))
        stream.extend((index, block) for block in range(records[index]["used_frames"] // FRAMES))
        stream.append(END)
    stride = length - 1
    for offset in range(0, len(stream) - 1, stride):
        pack = stream[offset:offset + length]
        duplicate_from = len(pack)
        if len(pack) < length:
            pack.extend(itertools.islice(itertools.cycle(stream), length - len(pack)))
        # Prefix fill supplies tensor positions and is excluded from loss.
        yield pack, int(offset > 0), duplicate_from


def consecutive_segments(pack):
    index = 0
    while index < len(pack):
        item = pack[index]
        if isinstance(item, int):
            index += 1
            continue
        recording, first = item
        stop = index + 1
        while stop < len(pack) and pack[stop] == (recording, first + stop - index):
            stop += 1
        yield index, stop, recording, first
        index = stop


class Frames:
    def __init__(self, records, directory, cache=None, decode_workers=4, *, native=False, max_edge=None):
        self.paths = [directory / row["file"] for row in records]
        self.cache = cache
        self.native = native
        self.max_edge = max_edge
        self.decoders = ThreadPoolExecutor(max_workers=decode_workers) if cache is None else None
        self.windows = {path: [] for path in self.paths}
        for path, start, count, context, _ in epoch_windows(records, directory, 64):
            self.windows[path].append((start, count, context * FRAMES))

    def read(self, row, first, stop):
        path = self.paths[row]
        first *= FRAMES
        stop *= FRAMES
        jobs = []
        for start, count, context in self.windows[path]:
            begin, end = max(first, start + context), min(stop, start + count)
            if begin < end:
                jobs.append((start, count, begin, end))

        def read_piece(job):
            start, count, begin, end = job
            frames = cached_frames(self.cache, path, start, count, mmap_mode="r", native=self.native,
                                   max_edge=self.max_edge)
            return frames[begin - start:end - start]

        if not jobs:
            raise ValueError(f"no frames in the requested span of {path.name}")
        pieces = self.decoders.map(read_piece, jobs) if self.decoders is not None else map(read_piece, jobs)
        pieces = list(pieces)
        frames = np.concatenate(pieces)
        if len(frames) != stop - first:
            raise ValueError(f"cached footage does not cover the packed span in {path.name}")
        return frames

    def close(self):
        if self.decoders is not None:
            self.decoders.shutdown()

def load_pack(dataset, spec):
    pack, begin, end = spec
    segments = []
    for start, stop, row, first in consecutive_segments(pack):
        warm = int(first > 0)
        last = first + stop - start
        rgb = frame_tensor(dataset.read(row, first - warm, last))
        segments.append((start, warm, rgb))
    return pack, begin, end, segments


@dataclass
class StagedPack:
    data: tuple
    ready: torch.cuda.Event
    transfer_start: torch.cuda.Event | None

    def consume(self):
        current = torch.cuda.current_stream()
        current.wait_event(self.ready)
        for _, _, frames in self.data[-1]:
            frames.record_stream(current)
        return self.data


class FramePrefetch:
    """Stage the next pack on a copy stream while the current pack is training."""

    def __init__(self, device, *, timing=False):
        self.device = torch.device(device)
        self.stream = torch.cuda.Stream(device=self.device)
        self.timing = timing

    def load(self, dataset, spec):
        pack, begin, end, segments = load_pack(dataset, spec)
        with torch.cuda.device(self.device):
            pinned = [(start, warm, frames.pin_memory()) for start, warm, frames in segments]
            ready = torch.cuda.Event(enable_timing=self.timing)
            transfer_start = torch.cuda.Event(enable_timing=True) if self.timing else None
            with torch.cuda.stream(self.stream):
                if transfer_start is not None:
                    transfer_start.record()
                staged = [(start, warm, frames.to(self.device, non_blocking=True))
                          for start, warm, frames in pinned]
                ready.record()
        return StagedPack((pack, begin, end, staged), ready, transfer_start)


def dense_video_loss(model, hidden, frames, warm, *blocks, balance_video=False, pixel_only=False,
                     flow_reference=None, flow_reference_mask=None, flow_previous=None,
                     flow_spatial_memory=None, flow_spatial_before=None):
    actual = torch.stack(blocks)
    grid = actual.shape[1:3]
    flow = model.heads.flow
    if flow is not None:
        aligned = actual[-len(hidden):]
        previous = None
        if flow.previous_grid is not None:
            first = aligned[0].new_zeros(aligned.shape[1:]) if flow_previous is None else flow_previous
            previous = torch.cat((first.unsqueeze(0), aligned[:-1]))
        predicted, velocity_error = flow.training_sample(hidden, aligned.detach().float(), flow_reference, flow_reference_mask,
                                         previous=previous, spatial_memory=flow_spatial_memory,
                                         spatial_before=flow_spatial_before, return_error=True)
    elif pixel_only:
        predicted = model.heads.predict_video_mean(hidden, grid)
    else:
        predicted, scale = model.heads.predict_video(hidden, grid, detach_scale_input=balance_video)
    if len(predicted) < len(actual):
        predicted = torch.cat((actual[:1].detach().to(predicted.dtype), predicted))
    skip = int(warm)
    decoded, _ = model.video.decode_blocks(torch.stack((predicted, actual), dim=0), None)
    truth = move_frames(frames, decoded.device)[0]
    decoded = decoded[..., :truth.shape[-2], :truth.shape[-1]].float() - truth.unsqueeze(0)
    start = FRAMES * skip
    per_frame = decoded[:, start:].abs().mean(dim=(2, 3, 4)).sum(dim=1)
    if flow is not None:
        flow_error = velocity_error[max(0, skip - (len(actual) - len(hidden))):].square()
        return torch.cat((per_frame, flow_error.mean(dim=(1, 2, 3)).sum()[None]))
    if pixel_only:
        return per_frame

    error = (actual[skip:].detach().float() - predicted[skip:].float()).square().mean(dim=(1, 2, 3))
    scale = scale.flatten()[-len(error):]
    latent = (0.5 * error / scale.square() + scale.log() + 0.5 * math.log(2 * math.pi)).sum()
    changes = decoded[0, max(0, start - 1):].diff(dim=0).abs().mean(dim=(1, 2, 3)).sum()
    coarse = per_frame.new_zeros(())
    if balance_video:
        coarse = F.avg_pool2d(decoded[0, start:], kernel_size=8).abs().mean(dim=(1, 2, 3)).sum()
    return torch.stack((per_frame[0], per_frame[1], latent, changes, coarse))


def encode_chunk(codec, frames, history):
    device = codec.basis.device
    state = codec.pad_frames(move_frames(history, device)).transpose(1, 2) if history is not None else None
    encoded, _ = codec.encode_blocks(move_frames(frames, device), state)
    return encoded[0]


def encode_segment(codec, rgb):
    grids = []
    chunk_frames = video_chunk_blocks(VideoSpec.from_frames(rgb).grid, 16) * FRAMES
    for start in range(0, rgb.size(1), chunk_frames):
        frames = rgb[:, start:start + chunk_frames]
        history = rgb[:, start - 2:start] if start else None
        grids.extend(checkpoint(encode_chunk, codec, frames, history, use_reentrant=False).unbind())
    return grids


@torch.no_grad()
def batch_true_history_mse(model, hidden, reference, previous, original, *, spatial_memory=None, spatial_before=None):
    """Score a short span from the current pack with the validation inference path."""
    generator = torch.Generator(device=hidden.device).manual_seed(23)
    latent = model.heads.flow.sample(hidden, previous.shape[1:3], reference=reference,
                                    previous=previous, spatial_memory=spatial_memory, spatial_before=spatial_before,
                                    generator=generator)
    sequence = torch.cat((previous[:1].to(latent.dtype), latent), dim=0).unsqueeze(0)
    rendered, _ = model.video.decode_blocks(sequence, None)
    target = move_frames(original, rendered.device)
    rendered = rendered[..., :target.shape[-2], :target.shape[-1]]
    return (rendered[:, FRAMES:].float().clamp(0, 1) - target).square().mean()


@dataclass
class PackedInputs:
    pack: list
    begin: int
    end: int
    ids: torch.Tensor
    inputs: torch.Tensor
    supervised: list
    segments: list
    specs: dict
    kl_loss: torch.Tensor


def prepare_packed(model, data, *, pixel_only):
    pack, begin, end, segments = data
    device = model.words.weight.device
    targets = {}
    encoded_segments = []
    segment_specs = {}
    for start, warm, rgb in segments:
        grids = encode_segment(model.video, rgb)
        targets.update((start + i, grid) for i, grid in enumerate(grids[warm:]))
        encoded_segments.append((start, warm, rgb, grids))
        if model.config.adaptive_resolution:
            segment_specs[start] = VideoSpec.from_frames(rgb)
    video_positions = list(targets)
    # Embed visual grids in bounded groups to keep activation memory small.
    is_present = torch.ones(1, device=device, dtype=torch.bool)
    empty_audio = torch.zeros(1, 2, model.config.latent, device=device)
    ids = torch.tensor([item if isinstance(item, int) else 0 for item in pack], device=device)
    tokens = model.words(ids)
    if video_positions:
        visual = model.blocks.sequence([Block(targets[i][None], empty_audio, ~is_present, is_present)
                                        for i in video_positions])[0]
        replacements = torch.tensor(video_positions, device=device)
        tokens = tokens.to(visual.dtype).index_copy(0, replacements, visual)
    first = model.format_embedding.weight[0].to(tokens.dtype)[None]
    inputs = torch.cat((first, tokens[:-1]))
    if segment_specs:
        specs = [segment_specs[start] for start, *_ in encoded_segments]
        conditions = model.size_condition(specs, inputs)
        counts = [len(grids) - warm for _, warm, _, grids in encoded_segments]
        segment_index = torch.tensor([i for i, count in enumerate(counts) for _ in range(count)],
                                     device=device)
        inputs = inputs.index_add(0, replacements, conditions[segment_index])
    supervised = [i for i in video_positions if begin <= i < end]
    kl_loss = inputs.new_zeros(())
    flow = model.heads.flow is not None
    if supervised and not (pixel_only or flow):
        positions = torch.tensor(supervised, device=device)
        conditioned, kl = model.input_motion.teacher(inputs[positions], tokens[positions],
                                                      is_present.expand(len(positions)))
        inputs = inputs.index_copy(0, positions, conditioned.to(inputs.dtype))
        kl_loss = kl.mean()
    return PackedInputs(pack, begin, end, ids, inputs, supervised, encoded_segments, segment_specs, kl_loss)


def visual_conv_cache(width, count, convolutions):
    """Save an evenly spaced subset of the flow refiner convolutions."""
    def context():
        seen = [0, 0]

        def policy(ctx, op, *args, **kwargs):
            if op == torch.ops.aten.convolution.default and args[1].shape == (width, width, 3, 3):
                index = int(ctx.is_recompute)
                seen[index] += 1
                position = seen[index]
                if position * count // convolutions > (position - 1) * count // convolutions:
                    return CheckpointPolicy.MUST_SAVE
            return CheckpointPolicy.PREFER_RECOMPUTE

        return create_selective_checkpoint_contexts(policy)

    return context


def score_packed(model, item, hidden, *, balance_video, pixel_only, output_chunk_blocks, ensure_format_grad,
                 cache_visual_convs):
    pack, begin, end, ids = item.pack, item.begin, item.end, item.ids
    device = hidden.device
    segment_specs = item.specs
    flow = model.heads.flow is not None
    boundary = [i for i in range(begin, end) if isinstance(pack[i], int)]
    text_loss = hidden.new_zeros(())
    if boundary:
        boundary = torch.tensor(boundary, device=device)
        logits = F.linear(hidden[boundary], model.words.weight)
        text_loss = F.cross_entropy(logits, ids[boundary], reduction="sum") / (end - begin)
    format_examples = [(start - 1, spec.bucket()) for start, spec in segment_specs.items()
                       if start >= 2 and begin <= start - 1 < end and pack[start - 2:start] == [START, VIDEO]]
    format_loss = hidden.new_zeros(())
    if format_examples:
        rows, labels = zip(*format_examples)
        format_loss = F.cross_entropy(model.size_classifier(hidden[list(rows)]),
                                      torch.tensor(labels, device=device))
    elif model.config.adaptive_resolution and ensure_format_grad:
        # Video continuations have no format label. Keep the parameter present in
        # the backward graph so ZeRO-2 can reduce it on the same ranks.
        format_loss = model.size_classifier(hidden[:1]).float().sum() * 0
    scores = []
    history_mse = None
    history_tokens = 0
    pixel_tokens = changes = 0
    checkpoint_options = {}
    if cache_visual_convs:
        checkpoint_options["context_fn"] = visual_conv_cache(
            model.config.flow_width, cache_visual_convs, 2 * model.config.flow_depth)
    for start, warm, rgb, grids in item.segments:
        first = max(begin, start)
        stop = min(end, start + len(grids) - warm)
        reference = None
        spatial_memory = None
        if flow and first < stop:
            reference_frames = rgb[:, :1].expand(-1, FRAMES, -1, -1, -1)
            reference = checkpoint(encode_chunk, model.video, reference_frames, None, use_reentrant=False)
            reference_enabled = torch.rand((), device=device) >= 0.25
            if model.config.flow_spatial_attention:
                attention = model.heads.flow.condition.spatial_attention
                spatial_memory = attention.prepare((reference,)).join(
                    attention.prepare(tuple(grid[None] for grid in grids[:stop - start + warm]), video_start=0))
            metric_start = max(first, start + 1 - warm)
            if history_mse is None and metric_start < stop:
                metric_end = min(metric_start + 4, stop)
                local = metric_start - start + warm
                history_tokens = metric_end - metric_start
                history_mse = batch_true_history_mse(
                    model, hidden[metric_start:metric_end], reference,
                    torch.stack(grids[local - 1:local - 1 + history_tokens]),
                    rgb[:, local * FRAMES:(local + history_tokens) * FRAMES],
                    spatial_memory=spatial_memory,
                    spatial_before=torch.arange(local, local + history_tokens, device=device))
        chunk_blocks = video_chunk_blocks(grids[0].shape[:2], output_chunk_blocks)
        for cursor in range(first, stop, chunk_blocks):
            finish = min(cursor + chunk_blocks, stop)
            count = finish - cursor
            local = cursor - start + warm
            has_warm = int(local > 0)
            offset = local - has_warm
            # One preceding block restores the decoder's two-frame causal history.
            # Within a supervised span that block is also predicted by the model.
            hidden_start = cursor - int(cursor > first)
            previous_index = hidden_start - start + warm - 1
            previous = grids[previous_index] if model.config.flow_previous_grid and previous_index >= 0 else None
            frame_range = slice(offset * FRAMES, (local + count) * FRAMES)
            reference_mask = None
            if reference is not None:
                # A reference image may condition only blocks after the image was visible.
                reference_mask = (torch.arange(hidden_start, finish, device=device) >= start + 1 - warm)
                reference_mask = reference_mask & reference_enabled
            scores.append(checkpoint(dense_video_loss, model, hidden[hidden_start:finish],
                                     rgb[:, frame_range], has_warm, *grids[offset:local + count],
                                     balance_video=balance_video, pixel_only=pixel_only,
                                     flow_reference=reference, flow_reference_mask=reference_mask,
                                     flow_previous=previous, flow_spatial_memory=spatial_memory,
                                     flow_spatial_before=torch.arange(hidden_start - start + warm,
                                                                      finish - start + warm, device=device)
                                     if spatial_memory is not None else None,
                                     use_reentrant=False, **checkpoint_options))
            pixel_tokens += count
            changes += count * FRAMES - (1 - has_warm)
    if pixel_tokens != len(item.supervised):
        raise RuntimeError("some video targets are missing pixel supervision")
    totals = torch.stack(scores).sum(dim=0) if scores else hidden.new_zeros(3 if flow else 2 if pixel_only else 5)
    frame_count = max(1, pixel_tokens * FRAMES)
    pixel_loss, codec_loss = (totals[:2] / frame_count).unbind()
    total = pixel_loss + 0.5 * codec_loss + text_loss + 0.1 * format_loss
    stats = {"pixel_l1": pixel_loss, "codec_reconstruction_l1": codec_loss, "boundary_loss": text_loss,
             "video_tokens": len(item.supervised), "pixel_supervised_tokens": pixel_tokens}
    if model.config.adaptive_resolution:
        stats.update(format_loss=format_loss, format_examples=len(format_examples))
    if flow:
        flow_loss = totals[2] / max(1, pixel_tokens)
        stats.update(flow_matching_loss=flow_loss, true_history_mse=history_mse if history_mse is not None else 0,
                     true_history_tokens=history_tokens)
        return total + flow_loss, stats
    if pixel_only:
        return total, stats

    latent, temporal, coarse = totals[2:].unbind()
    latent = latent / max(1, pixel_tokens)
    coarse = coarse / frame_count
    temporal = temporal / max(1, changes)
    temporal_weight = 0.1 if balance_video else 0.25
    total = pixel_loss + temporal_weight * temporal + 0.25 * coarse + 0.5 * codec_loss
    total = total + 0.05 * latent + 0.01 * item.kl_loss + text_loss
    stats.update(latent_loss=latent, temporal_l1=temporal, coarse_pixel_l1=coarse, video_kl=item.kl_loss)
    return total, stats


def packed_loss_batch(model, packs, timing=None, *, balance_video=False, pixel_only=False, output_chunk_blocks=4,
                      ensure_format_grad=False, cache_visual_convs=0):
    items = [prepare_packed(model, pack, pixel_only=pixel_only) for pack in packs]
    if timing is not None:
        timing["codec"].record()
    hidden, _ = model.backbone(torch.stack([item.inputs for item in items]))
    if timing is not None:
        timing["backbone"].record()
    losses, stats = zip(*(score_packed(model, item, states, balance_video=balance_video,
                                    pixel_only=pixel_only, output_chunk_blocks=output_chunk_blocks,
                                    ensure_format_grad=ensure_format_grad, cache_visual_convs=cache_visual_convs)
                          for item, states in zip(items, hidden, strict=True)), strict=True)
    return torch.stack(losses).mean(), stats


def packed_loss(model, data, timing=None, **options):
    loss, stats = packed_loss_batch(model, (data,), timing, **options)
    return loss, stats[0]


class PackedForward(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, data, *args, batch=False, **kwargs):
        compute = packed_loss_batch if batch else packed_loss
        return compute(self.model, data, *args, **kwargs)


def all_rank_objects(value, world_size):
    if world_size == 1:
        return [value]
    results = [None] * world_size
    dist.all_gather_object(results, value)
    return results


def checked_loss(loss, step, world_size):
    value = loss.detach()
    loss_value = float(value)
    if world_size == 1 and not math.isfinite(loss_value):
        raise RuntimeError(f"nonfinite packed loss at step {step}")
    if world_size > 1:
        finite = value.isfinite().to(torch.int32)
        dist.all_reduce(finite, op=dist.ReduceOp.MIN)
        if not finite.item():
            raise RuntimeError(f"nonfinite packed loss in distributed pack containing step {step}")
    return loss_value


def update_metrics(packs, *, duration=None):
    if duration is None:
        duration = sum(pack["step_seconds"] for pack in packs)
    per_update = {key: statistics.mean(pack[key] for pack in packs if key in pack)
                  for key in packs[-1] if key not in {"step", "true_history_mse", "true_history_tokens"}}
    history_tokens = sum(pack.get("true_history_tokens", 0) for pack in packs)
    if history_tokens:
        history_mse = sum(pack.get("true_history_mse", 0) * pack.get("true_history_tokens", 0) for pack in packs)
        per_update["true_history_psnr"] = -10 * math.log10(max(1e-12, history_mse / history_tokens))
    per_update.update({key: packs[-1][key] for key in ("data_step", "optimizer_updates", "epoch_progress",
                      "seq_length", "learning_rate")})
    for key in ("peak_allocated_mib", "peak_reserved_mib"):
        per_update[key] = max(pack[key] for pack in packs)
    video_tokens = sum(pack["video_tokens"] for pack in packs)
    per_update.update(video_tokens=video_tokens,
                      pixel_supervised_tokens=sum(pack["pixel_supervised_tokens"] for pack in packs),
                      batch_tokens=sum(pack["seq_length"] for pack in packs),
                      effective_batch_size=len(packs), step_seconds=duration,
                      pack_seconds=duration / len(packs), video_tokens_per_second=video_tokens / duration)
    return {f"train/{key}": value for key, value in per_update.items()}


def bootstrap_metrics(rows, prior_eval, grad_accum):
    metrics = {}
    group = []
    updates = 0
    for row in rows:
        group.append({**row, "data_step": row.get("data_step", row["step"])})
        if row["optimizer_updates"] > updates:
            updates = row["optimizer_updates"]
            metrics[updates] = update_metrics(group)
            group.clear()
    for file in prior_eval:
        previous = json.loads(file.read_text())
        step = previous["step"]
        if step % grad_accum:
            raise ValueError("historical eval is not on an optimizer update")
        metrics.setdefault(step // grad_accum, {}).update({f"eval/{key}": value
                                                           for key, value in previous["mean"].items()})
    return sorted(metrics.items())


def load_initial_weights(model, checkpoint):
    source_config = Config.from_checkpoint(checkpoint["config"])
    weights = checkpoint["model"]
    new_prefixes = ()
    if source_config.visual_head == "basis" and model.config.visual_head == "regional":
        replaced = ("heads.grid", "heads.basis", "heads.coefficients.", "heads.grid_residual.")
        weights = {name: value for name, value in weights.items() if not name.startswith(replaced)}
        new_prefixes += ("heads.regional.",)
    if model.config.adaptive_resolution and not source_config.adaptive_resolution:
        new_prefixes += ("size_projection.", "size_classifier.")
    if model.config.flow_previous_grid and not source_config.flow_previous_grid:
        new_prefixes += ("heads.flow.previous_grid.",)
    if model.config.flow_spatial_attention and not source_config.flow_spatial_attention:
        new_prefixes += ("heads.flow.condition.spatial_attention.",)
    if model.config.visual_head == "flow" and model.config.flow_seed_velocity and not source_config.flow_seed_velocity:
        new_prefixes += ("heads.flow.seed_velocity.",)
    if model.config.flow_cnn_spatial_layer and not source_config.flow_cnn_spatial_layer:
        new_prefixes += ("heads.flow.cnn_spatial_attention.",)
    if new_prefixes:
        missing, unexpected = model.load_state_dict(weights, strict=False)
        expected = {name for name in model.state_dict() if name.startswith(new_prefixes)}
        if set(missing) != expected or unexpected:
            raise ValueError(f"checkpoint initialization failed: {missing=}, {unexpected=}")
    else:
        model.load_state_dict(weights)


@torch.inference_mode()
def training_fit(model, ids, directory, records, output, step, max_edge, *, sample_indices=None):
    metrics = []
    preview = None
    indices = sorted({0, len(records) // 2, len(records) - 1}) if sample_indices is None else sample_indices
    for index in indices:
        record = records[index]
        count = min(5 * FRAMES, record["used_frames"] // FRAMES * FRAMES)
        if count < 2 * FRAMES:
            continue
        start = (record["used_frames"] - count) // (2 * FRAMES) * FRAMES
        frames = read_frames(directory / record["file"], start, count,
                             native=model.config.adaptive_resolution, max_edge=max_edge)
        rgb = move_frames(frame_tensor(frames), ids.device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            blocks = encode_blocks(model, rgb)
            spec = blocks[0].spec
            hidden = model.video_teacher_states(ids, spec or "landscape", blocks)[0][0, 1:]
            actual = torch.cat([block.video for block in blocks])
            rng = torch.Generator(device=ids.device).manual_seed(index)
            attention = model.heads.flow.condition.spatial_attention
            memory = (attention.prepare((actual[:1],)).join(
                attention.prepare(tuple(actual.split(1)), video_start=0)) if attention is not None else None)
            latent = model.heads.flow.sample(hidden, actual.shape[1:3], reference=actual[:1],
                                             previous=actual[:-1], spatial_memory=memory,
                                             spatial_before=torch.arange(1, len(actual), device=actual.device),
                                             steps=2, generator=rng)
            states = [CodecState(), CodecState()]
            images = [[], []]
            for position, block in enumerate(blocks):
                prediction = (block if position == 0 else
                              Block(latent[position - 1:position], block.audio, block.has_audio, spec=spec))
                for branch, source in enumerate((block, prediction)):
                    video, _, states[branch] = model.decode(source, states[branch], True, audio_enabled=False)
                    if position:
                        images[branch].append(video)
            recon, teacher = [torch.cat(sequence, dim=1) for sequence in images]
        target = rgb[:, FRAMES:]
        metrics.append({"codec_psnr": psnr(recon, target), "true_history_psnr": psnr(teacher, target)})
        if preview is None and (sample_indices is None or index == 0):
            preview = (target, recon, teacher)
    if preview is not None:
        save_preview(output, f"train-fit-{step:06d}", preview)
    if sample_indices is not None:
        return metrics
    if not metrics:
        raise ValueError("training fit evaluation requires at least one eligible clip")
    return {name: statistics.mean(row[name] for row in metrics) for name in metrics[0]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, help="Shiyan tokenizer for optional manifest captions")
    parser.add_argument("--frame-cache", type=Path)
    parser.add_argument("--decode-workers", type=int, default=4)
    parser.add_argument("--async-frame-prefetch", action="store_true",
                        help="pin and stage the next video pack on a separate CUDA stream")
    initialization = parser.add_mutually_exclusive_group()
    initialization.add_argument("--codec-checkpoint", type=Path)
    initialization.add_argument("--init-checkpoint", type=Path, help="initialize model weights with a new optimizer")
    initialization.add_argument("--random-init", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--swanlab-mode", choices=("online", "offline"), default="online")
    parser.add_argument("--require-online", action="store_true")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--seq-length", type=int, default=1024)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--eval-steps", type=int,
                        help="optimizer updates between evaluation and checkpoints (flow: 16, others: 64)")
    parser.add_argument("--keep-last-checkpoints", type=int,
                        help="retain this many numbered snapshots in addition to periodic snapshots")
    parser.add_argument("--keep-every", type=int, default=512,
                        help="keep a periodic snapshot at this optimizer-update interval")
    parser.add_argument("--save-first-update", action="store_true",
                        help="save a recovery checkpoint after the first update without running evaluation")
    distributed_optimizer = parser.add_mutually_exclusive_group()
    distributed_optimizer.add_argument("--shard-optimizer", action="store_true",
                                       help="partition AdamW optimizer states across DDP ranks")
    distributed_optimizer.add_argument("--deepspeed-zero2", action="store_true",
                                       help="use the DeepSpeed ZeRO-2 engine")
    parser.add_argument("--warmup-updates", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--min-lr-ratio", type=float, help="final fraction of peak LR for cosine decay")
    parser.add_argument("--train-fit-eval", action="store_true", help="run fixed teacher-forced training-set probes")
    parser.add_argument("--distributed-eval", action="store_true", help="spread evaluation clips across ranks")
    parser.add_argument("--channels-last-flow", action="store_true")
    parser.add_argument("--fused-video-time-filter", action=argparse.BooleanOptionalAction,
                        help="compile the BF16 three-frame video codec filter (default for the flow head)")
    parser.add_argument("--output-chunk-blocks", type=int, default=4)
    parser.add_argument("--cache-visual-convs", type=int, default=0,
                        help="cache selected refiner convolutions instead of recomputing them in backward")
    parser.add_argument("--defer-loss-check", action="store_true",
                        help="check finite loss after DDP backward and before the optimizer update")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--resume", action="store_true")
    loss_mode = parser.add_mutually_exclusive_group()
    loss_mode.add_argument("--balance-video-loss", action="store_true")
    loss_mode.add_argument("--pixel-only", action="store_true",
                           help="train with RGB prediction, codec reconstruction and video marker losses")
    parser.add_argument("--visual-head", choices=("basis", "regional", "flow"), default="basis")
    parser.add_argument("--flow-previous-grid", action=argparse.BooleanOptionalAction,
                        help="condition the flow head on the previous spatial grid (default for new flow runs)")
    parser.add_argument("--flow-spatial-attention", action=argparse.BooleanOptionalAction,
                        help="let the flow head read reference images and previous video grids")
    parser.add_argument("--flow-cnn-spatial-layer", type=int,
                        help="also read spatial history after this flow CNN residual block (1-based, 0 disables)")
    resolution = parser.add_mutually_exclusive_group()
    resolution.add_argument("--native-resolution", dest="native_resolution", action="store_true")
    resolution.add_argument("--fixed-resolution", dest="native_resolution", action="store_false")
    parser.add_argument("--max-video-edge", type=int, help="optionally cap the long edge without changing aspect")
    parser.set_defaults(native_resolution=None)
    parser.add_argument("--restart-warmup", action="store_true")
    parser.add_argument("--bootstrap-history", action="store_true")
    parser.add_argument("--prior-eval", type=Path, action="append", default=[])
    args = parser.parse_args()
    world_size = int(os.getenv("WORLD_SIZE", "1"))
    rank = int(os.getenv("RANK", "0"))
    local_rank = int(os.getenv("LOCAL_RANK", "0"))
    primary = rank == 0
    if args.shard_optimizer and world_size < 2:
        parser.error("--shard-optimizer requires a torchrun launch with multiple GPUs")
    if args.deepspeed_zero2:
        if world_size < 2 or args.grad_accum != 1:
            parser.error("--deepspeed-zero2 requires multiple ranks with --grad-accum 1")
        if args.channels_last_flow:
            parser.error("DeepSpeed ZeRO-2 requires contiguous convolution parameters")
        try:
            import deepspeed
        except ImportError as error:
            parser.error(f"DeepSpeed is unavailable: {error}")
    if args.eval_steps is None:
        args.eval_steps = 16 if args.visual_head == "flow" else 64
    if args.keep_last_checkpoints is not None and (args.keep_last_checkpoints < 1
                                                   or args.keep_every < 1):
        parser.error("checkpoint retention counts must be positive")
    native = args.native_resolution
    previous_grid = args.flow_previous_grid
    spatial_attention = args.flow_spatial_attention
    cnn_spatial_layer = args.flow_cnn_spatial_layer
    if args.resume and (native is None or previous_grid is None or spatial_attention is None
                        or cnn_spatial_layer is None):
        header = torch.load(args.output / "checkpoint.pt", map_location="cpu", weights_only=True, mmap=True)
        saved_config = Config.from_checkpoint(header["config"])
        del header
        if native is None:
            native = saved_config.adaptive_resolution
        if previous_grid is None:
            previous_grid = saved_config.flow_previous_grid
        if spatial_attention is None:
            spatial_attention = saved_config.flow_spatial_attention
        if cnn_spatial_layer is None:
            cnn_spatial_layer = saved_config.flow_cnn_spatial_layer
    if native is None:
        native = args.visual_head == "flow"
    if previous_grid is None:
        previous_grid = args.visual_head == "flow"
    if previous_grid and args.visual_head != "flow":
        parser.error("--flow-previous-grid requires --visual-head flow")
    if spatial_attention is None:
        spatial_attention = args.visual_head == "flow"
    if spatial_attention and args.visual_head != "flow":
        parser.error("--flow-spatial-attention requires --visual-head flow")
    cnn_spatial_layer = cnn_spatial_layer or 0
    if cnn_spatial_layer and not spatial_attention:
        parser.error("--flow-cnn-spatial-layer requires --flow-spatial-attention")
    if native and args.visual_head != "flow":
        parser.error("native resolution requires --visual-head flow")
    if args.max_video_edge is not None and (not native or args.max_video_edge < 1):
        parser.error("--max-video-edge requires native resolution and a positive edge")
    if args.min_lr_ratio is not None and not 0 <= args.min_lr_ratio <= 1:
        parser.error("--min-lr-ratio must be between zero and one")
    if args.train_fit_eval and args.visual_head != "flow":
        parser.error("--train-fit-eval requires --visual-head flow")
    if args.channels_last_flow and args.visual_head != "flow":
        parser.error("--channels-last-flow requires --visual-head flow")
    if args.require_online and args.swanlab_mode != "online":
        parser.error("--require-online requires --swanlab-mode online")
    config = (Config.flow_video(adaptive_resolution=native, previous_grid=previous_grid,
                                spatial_attention=spatial_attention, cnn_spatial_layer=cnn_spatial_layer)
              if args.visual_head == "flow"
              else Config(visual_head=args.visual_head))
    if not 0 <= config.flow_cnn_spatial_layer <= config.flow_depth:
        parser.error("--flow-cnn-spatial-layer must be between zero and the number of CNN residual blocks")
    if (not 0 <= args.cache_visual_convs <= 2 * config.flow_depth
            or (args.cache_visual_convs and args.visual_head != "flow")):
        parser.error("--cache-visual-convs requires a flow head and a count within the refiner depth")
    if args.defer_loss_check and (args.deepspeed_zero2 or args.grad_accum != 1):
        parser.error("--defer-loss-check requires PyTorch with --grad-accum 1")
    if args.visual_head == "flow" and (args.pixel_only or args.balance_video_loss):
        parser.error("--visual-head flow selects its own flow-matching objective")
    if args.visual_head == "regional" and not args.pixel_only:
        parser.error("--visual-head regional requires --pixel-only")
    if (not 8 <= args.seq_length <= config.max_positions
            or min(args.epochs, args.grad_accum, args.eval_steps, args.decode_workers,
                   args.output_chunk_blocks) < 1):
        parser.error("invalid sequence length, epochs or gradient accumulation")
    if args.warmup_updates < 0 or not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("invalid learning rate or warmup")
    if args.restart_warmup and not args.resume:
        parser.error("--restart-warmup requires --resume")
    if args.resume and (args.init_checkpoint is not None or args.random_init):
        parser.error("--init-checkpoint and --random-init start a new run")
    if not args.resume and not (args.codec_checkpoint or args.init_checkpoint or args.random_init):
        parser.error("a new run requires --codec-checkpoint, --init-checkpoint or --random-init")
    if (args.bootstrap_history and not args.resume) or (args.prior_eval and not args.bootstrap_history):
        parser.error("historical evaluations require --resume --bootstrap-history")
    torch.cuda.set_device(local_rank)
    if world_size > 1:
        dist.init_process_group("nccl", device_id=torch.device("cuda", local_rank))
    if primary:
        args.output.mkdir(parents=True, exist_ok=args.resume)
    if args.frame_cache is not None and primary:
        args.frame_cache.mkdir(parents=True, exist_ok=True)
    if world_size > 1:
        dist.barrier()
    manifest = json.loads(args.manifest.read_text())
    if args.tokenizer:
        from tokenizers import Tokenizer

        tokenizer = Tokenizer.from_file(str(args.tokenizer))
        if any(tokenizer.token_to_id(token) != value for token, value in VIDEO_MARKERS):
            parser.error("--tokenizer must use the original Shiyan video marker IDs")
        for record in manifest["train"]:
            if record.get("caption") and "text_ids" not in record:
                record["text_ids"] = tokenizer.encode(record["caption"]).ids
    for record in manifest["train"]:
        if any(not isinstance(token, int) or not 0 <= token < config.vocab_size or token in (START, VIDEO, END)
               for token in record.get("text_ids", ())):
            parser.error("manifest text_ids must be in-vocabulary tokens excluding video markers")
    dataset = Frames(manifest["train"], args.manifest.parent, args.frame_cache, args.decode_workers,
                     native=native, max_edge=args.max_video_edge)
    loader = (FramePrefetch(torch.device("cuda", local_rank)).load
              if args.async_frame_prefetch else load_pack)
    expected = len(list(pack_epoch(manifest["train"], args.seq_length, args.seed)))
    if expected % world_size:
        raise ValueError(f"{expected} packs per epoch cannot be evenly assigned to {world_size} ranks")
    rank_packs = expected // world_size
    effective_accum = args.grad_accum * world_size
    total_updates = math.ceil(rank_packs / args.grad_accum) * args.epochs
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("high")
    with torch.device("cuda"):
        model = ShiyanVideo(config)
    fused_video_time_filter = args.fused_video_time_filter
    if fused_video_time_filter is None:
        fused_video_time_filter = config.visual_head == "flow" and config.detail_video
    model.video.encoder_filter.use_fused = fused_video_time_filter
    model.video.decoder_filter.use_fused = fused_video_time_filter
    if not args.deepspeed_zero2:
        model.layers.to(torch.bfloat16)
    if args.channels_last_flow:
        model.heads.flow.to(memory_format=torch.channels_last)
    params = [param for param in model.parameters() if param.requires_grad]
    if args.shard_optimizer:
        from torch.distributed.optim import ZeroRedundancyOptimizer

        optimizer = ZeroRedundancyOptimizer(params, optimizer_class=torch.optim.AdamW,
                                            lr=args.learning_rate, fused=True)
    else:
        optimizer = torch.optim.AdamW(params, lr=args.learning_rate, fused=True)
    loss_recipe = ("flow_rgb" if args.visual_head == "flow" else
                   "pixel_only" if args.pixel_only else "balanced_dense_rgb" if args.balance_video_loss else "dense_rgb")
    signature_config = asdict(config)
    if not previous_grid:
        signature_config.pop("flow_previous_grid")
    if not spatial_attention:
        signature_config.pop("flow_spatial_attention")
    if not cnn_spatial_layer:
        signature_config.pop("flow_cnn_spatial_layer")
    if not native:
        signature_config.pop("adaptive_resolution")
    if args.tokenizer:
        signature_config["caption_tokenizer"] = str(args.tokenizer.resolve())
    if args.max_video_edge is not None:
        signature_config["max_video_edge"] = args.max_video_edge
    if args.min_lr_ratio is not None:
        signature_config["min_lr_ratio"] = args.min_lr_ratio
    if args.output_chunk_blocks != 4:
        signature_config["output_chunk_blocks"] = args.output_chunk_blocks
    if args.deepspeed_zero2:
        signature_config["distributed_optimizer"] = "deepspeed-zero2"
    if args.visual_head != "flow":
        signature_config.pop("flow_width")
        signature_config.pop("flow_depth")
    if args.visual_head == "basis":
        signature_config.pop("visual_head")
    signature = (signature_config, str(args.manifest.resolve()), args.seed, args.seq_length,
                 effective_accum, args.learning_rate, loss_recipe)
    saved = args.output / "checkpoint.pt"
    journal = args.output / "train.jsonl"
    deepspeed_dir = args.output / "deepspeed"
    completed = updates = 0
    kept = []
    warmup_origin = 0
    warmup_rate = 0.0
    resume_state = None
    if args.resume:
        state = torch.load(saved, map_location="cpu", weights_only=True, mmap=True)
        if (state["signature"] != signature or state["epoch"] > args.epochs
                or state.get("world_size", 1) != world_size):
            raise ValueError("checkpoint is incompatible with this run")
        model.load_state_dict(state["model"])
        if not args.deepspeed_zero2:
            optimizer.load_state_dict(state["optimizer"])
        resume_rng = (state["rng_by_rank"][rank] if "rng_by_rank" in state
                      else (state["rng"], state["cuda_rng"]))
        completed, updates = state.get("data_step", state["step"]), state["updates"]
        if args.restart_warmup:
            prior_rate = args.learning_rate if args.deepspeed_zero2 else optimizer.param_groups[0]["lr"]
            warmup_origin, warmup_rate = updates, state.get("learning_rate", prior_rate)
        else:
            warmup_origin, warmup_rate = state.get("warmup_origin", 0), state.get("warmup_rate", 0.0)
        resume_state = state.get("deepspeed_tag")
        del state
        if primary:
            kept = [row for row in map(json.loads, journal.read_text().splitlines())
                    if row.get("data_step", row["step"]) <= completed]
            if len(kept) != completed:
                raise ValueError("training journal does not match restored checkpoint")
            pending = journal.with_suffix(".tmp")
            pending.write_text("".join(json.dumps(row) + "\n" for row in kept))
            pending.replace(journal)
    elif not args.random_init:
        state = torch.load(args.init_checkpoint or args.codec_checkpoint, map_location="cpu",
                           weights_only=True, mmap=True)
        if args.init_checkpoint is not None:
            load_initial_weights(model, state)
        else:
            for key in ("video", "audio"):
                getattr(model, key).load_state_dict({name.removeprefix(key + "."): value
                                                     for name, value in state["model"].items()
                                                     if name.startswith(key + ".")})
        del state
    forward = PackedForward(model)
    if args.deepspeed_zero2:
        forward, optimizer, _, _ = deepspeed.initialize(
            model=forward, optimizer=optimizer, dist_init_required=False,
            config={
                "train_batch_size": world_size, "train_micro_batch_size_per_gpu": 1,
                "gradient_accumulation_steps": 1, "gradient_clipping": 1.0,
                "torch_autocast": {"enabled": True, "dtype": "bfloat16"},
                "zero_allow_untested_optimizer": True,
                "zero_optimization": {"stage": 2, "overlap_comm": True,
                                      "contiguous_gradients": True, "reduce_bucket_size": 25_000_000,
                                      "allgather_bucket_size": 25_000_000,
                                      "ignore_unused_parameters": True},
            },
        )
        if args.resume:
            if resume_state is None:
                raise ValueError("checkpoint is missing its DeepSpeed optimizer tag")
            loaded, _ = forward.load_checkpoint(str(deepspeed_dir), tag=resume_state)
            if loaded is None:
                raise ValueError(f"could not restore DeepSpeed optimizer checkpoint {resume_state}")
    elif world_size > 1:
        forward = DistributedDataParallel(forward, device_ids=[local_rank],
                                          find_unused_parameters=True, gradient_as_bucket_view=True)
    if args.resume:
        torch.set_rng_state(resume_rng[0])
        torch.cuda.set_rng_state(resume_rng[1])
    elif world_size > 1:
        torch.manual_seed(args.seed + rank)
        torch.cuda.manual_seed(args.seed + rank)
    run_mode = {"pixel_only": "pixel-only", "balanced_dense_rgb": "balanced-rgb", "dense_rgb": "dense-rgb",
                "flow_rgb": "rgb"}
    run_name = f"lack-packed-rope-{args.visual_head}-{run_mode[loss_recipe]}-{args.seq_length}"
    run = swanlab.init(project="shiyan-video", public=False, mode=args.swanlab_mode,
                       on_online_error="raise" if args.require_online else "offline",
                       id=args.run_id, resume="allow", name=run_name,
                       log_dir=str(args.output / "swanlog")) if primary else None
    launch_info = {"seq_length": args.seq_length, "packs_per_epoch": expected, "epochs": args.epochs,
                      "total_optimizer_updates": total_updates, "random_init": args.random_init,
                      "max_video_edge": args.max_video_edge,
                      "async_frame_prefetch": args.async_frame_prefetch,
                      "fused_video_time_filter": fused_video_time_filter,
                      "cache_visual_convs": args.cache_visual_convs, "defer_loss_check": args.defer_loss_check,
                      "position_encoding": config.position_encoding, "grad_accum": args.grad_accum,
                      "world_size": world_size, "effective_packs_per_update": effective_accum,
                      "shard_optimizer": args.shard_optimizer,
                      "deepspeed_zero2": args.deepspeed_zero2,
                      "eval_every_optimizer_steps": args.eval_steps,
                      "frame_cache": str(args.frame_cache) if args.frame_cache else None,
                      "decode_workers": args.decode_workers, "loss_recipe": loss_recipe,
                      "visual_head": args.visual_head,
                      "flow_previous_grid": previous_grid,
                      "flow_spatial_attention": spatial_attention,
                      "flow_cnn_spatial_layer": cnn_spatial_layer,
                      "parameters": sum(p.numel() for p in params),
                      "flow_head_parameters": sum(p.numel() for p in model.heads.flow.parameters())
                      if model.heads.flow is not None else None,
                      "init_checkpoint": str(args.init_checkpoint) if args.init_checkpoint else None}
    if primary:
        print(json.dumps(launch_info), flush=True)
    if primary and args.bootstrap_history:
        for update, metrics in bootstrap_metrics(kept, args.prior_eval, effective_accum):
            run.log(metrics, step=update)

    def save_checkpoint(data_step):
        tag = None
        if args.deepspeed_zero2:
            tag = f"step-{updates:06d}"
            if not forward.save_checkpoint(str(deepspeed_dir), tag=tag, save_latest=False):
                raise RuntimeError(f"failed to save DeepSpeed checkpoint {tag}")
        if args.shard_optimizer:
            optimizer.consolidate_state_dict(to=0)
        rng_by_rank = all_rank_objects((torch.get_rng_state(), torch.cuda.get_rng_state()), world_size)
        if not primary:
            return
        temporary = saved.with_suffix(".tmp")
        torch.save({"model": model.state_dict(), "config": asdict(config),
                    "optimizer": None if args.deepspeed_zero2 else optimizer.state_dict(),
                    "signature": signature, "epoch": data_step // expected, "updates": updates,
                    "step": updates, "data_step": data_step, "warmup_origin": warmup_origin,
                    "warmup_rate": warmup_rate, "rng": rng_by_rank[0][0],
                    "cuda_rng": rng_by_rank[0][1], "rng_by_rank": rng_by_rank,
                    "world_size": world_size, "deepspeed_tag": tag,
                    "learning_rate": optimizer.param_groups[0]["lr"]}, temporary)
        temporary.replace(saved)
        snapshot = args.output / f"checkpoint-{updates:06d}.pt"
        snapshot.hardlink_to(saved)
        if args.keep_last_checkpoints is not None:
            numbered = sorted(args.output.glob("checkpoint-[0-9][0-9][0-9][0-9][0-9][0-9].pt"))
            for old in numbered[:-args.keep_last_checkpoints]:
                if int(old.stem.rsplit("-", 1)[1]) % args.keep_every:
                    old.unlink()
                    if args.deepspeed_zero2:
                        shutil.rmtree(deepspeed_dir / old.stem.replace("checkpoint-", "step-", 1))

    def evaluate_and_save(data_step):
        save_checkpoint(data_step)
        parallel_eval = args.distributed_eval and world_size > 1
        if not primary and not parallel_eval:
            return
        optimizer.zero_grad(set_to_none=True)
        ids = torch.empty(1, 0, device="cuda", dtype=torch.long)
        if parallel_eval:
            valid_count = min(len(manifest["validation"]), 3)
            valid_ids = list(range(rank, valid_count, world_size))
            fit_count = len(manifest["train"])
            fit_ids = [i for j, i in enumerate(sorted({0, fit_count // 2, fit_count - 1}))
                       if (valid_count + j) % world_size == rank]
            valid = validation(model, ids, args.manifest.parent, manifest["validation"], args.output, None, updates,
                               max_edge=args.max_video_edge, sample_indices=valid_ids)
            fit = (training_fit(model, ids, args.manifest.parent, manifest["train"], args.output, updates,
                                args.max_video_edge, sample_indices=fit_ids) if args.train_fit_eval else [])
            parts = all_rank_objects((list(zip(valid_ids, valid, strict=True)), fit), world_size)
            if not primary:
                return
            samples = [metrics for _, metrics in sorted(itertools.chain.from_iterable(v for v, _ in parts))]
            summary = {key: statistics.mean(sample[key] for sample in samples) for key in samples[0]}
            (args.output / "validation.json").write_text(
                json.dumps({"step": updates, "mean": summary, "samples": samples}, indent=2))
            fits = list(itertools.chain.from_iterable(f for _, f in parts))
            if args.train_fit_eval and not fits:
                raise ValueError("training fit evaluation requires at least one eligible clip")
            if fits:
                summary.update({f"train_fit_{name}": statistics.mean(row[name] for row in fits)
                                for name in fits[0]})
        else:
            summary = validation(model, ids, args.manifest.parent, manifest["validation"], args.output, None, updates,
                                 max_edge=args.max_video_edge)
            if args.train_fit_eval:
                fit = training_fit(model, ids, args.manifest.parent, manifest["train"], args.output, updates,
                                   args.max_video_edge)
                summary.update({f"train_fit_{name}": value for name, value in fit.items()})
        with (args.output / "eval.jsonl").open("a", encoding="utf-8") as log:
            log.write(json.dumps({"step": updates, "data_step": data_step, **summary}) + "\n")
        run.log({f"eval/{key}": value for key, value in summary.items()}, step=updates)

    pending_metrics = []
    track_basis = args.visual_head == "basis" and (args.balance_video_loss or args.pixel_only)
    log_context = journal.open("a", buffering=1) if primary else nullcontext()
    with ThreadPoolExecutor(max_workers=1) as pool, log_context as log:
        for epoch in range(completed // expected + 1, args.epochs + 1):
            start_index = max(0, completed - (epoch - 1) * expected) // world_size
            packs = itertools.islice(pack_epoch(manifest["train"], args.seq_length, args.seed + epoch),
                                     start_index * world_size + rank, None, world_size)
            pending = pool.submit(loader, dataset, next(packs))
            for index in range(start_index, rank_packs):
                step = (epoch - 1) * expected + index * world_size + rank + 1
                begin = time.perf_counter()
                payload = pending.result()
                data_wait = time.perf_counter() - begin
                data = payload.consume() if isinstance(payload, StagedPack) else payload
                following = next(packs, None)
                if following is not None:
                    pending = pool.submit(loader, dataset, following)
                accum_pos = index % args.grad_accum
                group = min(args.grad_accum, rank_packs - (index - accum_pos))
                updated = accum_pos + 1 == group
                fraction = min(1, (updates - warmup_origin + 1) / max(1, args.warmup_updates))
                lr = warmup_rate + (args.learning_rate - warmup_rate) * fraction
                if args.min_lr_ratio is not None and fraction == 1.:
                    warmup_end = warmup_origin + args.warmup_updates
                    progress = (updates + 1 - warmup_end) / max(1, total_updates - warmup_end)
                    decay = (1. + math.cos(math.pi * max(0., min(1., progress)))) / 2.
                    lr *= args.min_lr_ratio + (1. - args.min_lr_ratio) * decay
                if accum_pos == 0:
                    optimizer.zero_grad(set_to_none=True)
                    optimizer.param_groups[0]["lr"] = lr
                timing = None
                if index % 4 == 0:
                    timing = {name: torch.cuda.Event(enable_timing=True)
                              for name in ("start", "codec", "backbone", "output")}
                    timing["start"].record()
                # Checkpoint recomputation must rebuild casts made by the forward pass.
                sync_context = forward.no_sync() if world_size > 1 and not updated else nullcontext()
                with sync_context:
                    with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                        loss, stats = forward(data, timing, balance_video=args.balance_video_loss,
                                              pixel_only=args.pixel_only,
                                              output_chunk_blocks=args.output_chunk_blocks,
                                              ensure_format_grad=args.deepspeed_zero2,
                                              cache_visual_convs=args.cache_visual_convs)
                    if timing is not None:
                        timing["output"].record()
                    if not args.defer_loss_check:
                        loss_value = checked_loss(loss, step, world_size)
                    if args.deepspeed_zero2:
                        forward.backward(loss)
                    else:
                        (loss / group).backward()
                    if args.defer_loss_check:
                        loss_value = checked_loss(loss, step, world_size)
                if step == 1 and not args.deepspeed_zero2:
                    if model.heads.flow is not None:
                        visual = (("flow_output", model.heads.flow.output.weight),
                                  ("flow_attention", model.heads.flow.condition.coarse_attention[0].self_attn.in_proj_weight))
                    elif model.heads.regional is not None:
                        visual = (("video_regions", model.heads.regional.regions.weight),)
                    else:
                        visual = (("video_basis", model.heads.basis),
                                  ("video_coefficients", model.heads.coefficients.weight))
                    for name, parameter in (("video_encoder", model.video.pack_frames.weight),
                                            ("video_decoder", model.video.decoder_out[-1].weight),
                                            ("transformer", model.layers[0].qkv.weight), *visual):
                        if parameter.grad is None or torch.count_nonzero(parameter.grad).item() == 0:
                            raise RuntimeError(f"{name} did not receive an end-to-end gradient")
                        stats[f"{name}_gradient_norm"] = float(parameter.grad.norm())
                if args.deepspeed_zero2:
                    forward.step()
                    updates += 1
                elif updated:
                    torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
                    if track_basis:
                        basis = model.heads.basis.detach()
                        previous_basis = basis.clone()
                        stats["basis_grad_norm"] = model.heads.basis.grad.norm()
                        stats["coefficient_grad_norm"] = model.heads.coefficients.weight.grad.norm()
                    optimizer.step()
                    if track_basis:
                        stats["basis_update_relative"] = (basis - previous_basis).norm() / previous_basis.norm()
                        del previous_basis
                    updates += 1
                stats = {name: float(value.detach()) if isinstance(value, torch.Tensor) else value
                         for name, value in stats.items()}
                if timing is not None:
                    phases = ("start", "codec", "backbone", "output")
                    for before, after in zip(phases, phases[1:]):
                        stats[f"{after}_seconds"] = timing[before].elapsed_time(timing[after]) / 1000
                duration = time.perf_counter() - begin
                stats.update(loss=loss_value, epoch_progress=step / expected, seq_length=args.seq_length,
                             optimizer_updates=updates, learning_rate=lr, step_seconds=duration,
                             data_wait_seconds=data_wait, video_tokens_per_second=stats["video_tokens"] / duration,
                             effective_batch_size=group * world_size,
                             peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
                             peak_reserved_mib=torch.cuda.max_memory_reserved() / 2**20)
                record = {"step": updates, "data_step": step, **stats}
                if world_size == 1:
                    log.write(json.dumps(record) + "\n")
                pending_metrics.append(record)
                if updated:
                    rank_records = all_rank_objects(pending_metrics, world_size)
                    global_records = sorted(itertools.chain.from_iterable(rank_records),
                                            key=lambda row: row["data_step"])
                    completed_step = global_records[-1]["data_step"]
                    update_duration = max(sum(row["step_seconds"] for row in records)
                                          for records in rank_records)
                    pending_metrics.clear()
                    if primary:
                        if world_size > 1:
                            log.write("".join(json.dumps(row) + "\n" for row in global_records))
                        metrics = update_metrics(global_records, duration=update_duration)
                        run.log(metrics, step=updates)
                        print(json.dumps({"step": updates, **metrics}), flush=True)
                    if updates % args.eval_steps == 0 or completed_step == expected * args.epochs:
                        evaluate_and_save(completed_step)
                        if world_size > 1:
                            dist.barrier()
                    elif updates == 1 and args.save_first_update:
                        save_checkpoint(completed_step)
                        if world_size > 1:
                            dist.barrier()
    dataset.close()
    if primary:
        swanlab.finish()
    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
