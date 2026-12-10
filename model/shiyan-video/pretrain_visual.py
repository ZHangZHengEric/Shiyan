"""Single-GPU, video-only next-block pretraining with held-out continuation samples."""

import argparse
import itertools
import json
import math
import random
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

import av
import numpy as np
import swanlab
import torch
from PIL import Image, ImageDraw
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from shiyan_video.model import FPS, FRAMES, Block, CodecState, Config, ShiyanVideo, VideoSpec, video_chunk_blocks
from shiyan_video.training import block_likelihood

HEIGHT, WIDTH = 288, 512
CONTEXT_BLOCKS = 2
PARALLEL_BLOCKS = 8


def epoch_windows(records, directory, window_blocks):
    """Cover each target block once, with up to two preceding context blocks."""
    windows = []
    for record in records:
        blocks = record["used_frames"] // FRAMES
        target_start = 0
        while target_start < blocks:
            start = max(0, target_start - CONTEXT_BLOCKS)
            stop = min(start + window_blocks, blocks)
            complete = stop == blocks and record["used_frames"] == record["frames"]
            windows.append((directory / record["file"], start * FRAMES, (stop - start) * FRAMES,
                            target_start - start, complete))
            target_start = stop
    return windows


def display_turns(stream, frame):
    rotation = getattr(stream, "side_data", {}).get("DISPLAYMATRIX")
    if rotation is None:
        rotation = getattr(frame, "rotation", None)
    if rotation is None:
        matrix = next((item for item in frame.side_data if item.type.name == "DISPLAYMATRIX"), None)
        if matrix is not None:
            xx, xy = np.frombuffer(bytes(matrix), dtype=np.int32, count=2)
            rotation = -math.degrees(math.atan2(xy, xx))
    if rotation is None:
        rotation = float(stream.metadata.get("rotate", 0))
    return round(rotation / 90) % 4


def read_frames(path, start, count, *, native=False, max_edge=None):
    with av.open(str(path)) as video:
        stream = video.streams.video[0]
        stream.thread_type = "AUTO"
        origin = stream.start_time or 0
        tick = float(stream.time_base)
        if start:
            video.seek(origin + int(start / FPS / tick), stream=stream, backward=True)
        decoded = video.decode(stream)
        if native:
            first = next(decoded, None)
            if first is None:
                raise ValueError(f"no frames at offset {start} in {path.name}")
            turns = display_turns(stream, first)
            width, height = first.width, first.height
            if max_edge and max(width, height) > max_edge:
                scale = max_edge / max(width, height)
                width, height = max(1, round(width * scale)), max(1, round(height * scale))
            spec = VideoSpec(height, width) if turns % 2 else VideoSpec(width, height)
            decoded = itertools.chain((first,), decoded)
        else:
            spec, turns = VideoSpec(WIDTH, HEIGHT), 0
            scale = min(WIDTH / stream.width, HEIGHT / stream.height)
            width, height = round(stream.width * scale), round(stream.height * scale)
        display_width, display_height = (height, width) if turns % 2 else (width, height)
        left, top = (spec.width - display_width) // 2, (spec.height - display_height) // 2
        frames = np.zeros((count, spec.height, spec.width, 3), np.uint8)
        i = 0
        for frame in decoded:
            seconds = (frame.pts - origin) * tick
            if seconds + 0.5 / FPS + 1e-6 < (start + i) / FPS:
                continue
            resized = frame.reformat(width=width, height=height, format="rgb24").to_ndarray()
            if turns:
                resized = np.rot90(resized, turns)
            while seconds + 0.5 / FPS + 1e-6 >= (start + i) / FPS:
                frames[i, top:top + display_height, left:left + display_width] = resized
                i += 1
                if i == count:
                    return frames
    raise ValueError(f"decoded {i}/{count} frames at offset {start} in {path.name}")


def cached_frames(cache, path, start, count, *, mmap_mode=None, native=False, max_edge=None):
    if cache is None:
        return read_frames(path, start, count, native=native, max_edge=max_edge)
    source = path.stat()
    suffix = "-native" if native else ""
    if max_edge:
        suffix += f"-edge{max_edge}"
    filename = f"{path.stem}-{source.st_size}-{source.st_mtime_ns}-{start}-{count}{suffix}.npy"
    destination = cache / filename
    try:
        frames = np.load(destination, allow_pickle=False, mmap_mode=mmap_mode)
    except FileNotFoundError:
        frames = read_frames(path, start, count, native=native, max_edge=max_edge)
        with tempfile.NamedTemporaryFile(dir=cache, suffix=".tmp", delete=False) as temporary:
            pending = Path(temporary.name)
            try:
                np.save(temporary, frames, allow_pickle=False)
                temporary.flush()
                pending.replace(destination)
            finally:
                pending.unlink(missing_ok=True)
    if (frames.ndim != 4 or len(frames) != count or frames.shape[-1] != 3 or frames.dtype != np.uint8
            or min(frames.shape[1:3]) < 1 or (not native and frames.shape[1:3] != (HEIGHT, WIDTH))):
        raise ValueError(f"invalid decoded frame cache entry {destination}")
    return frames


def frame_tensor(frames):
    if frames.ndim == 4:
        frames = frames[None]
    return torch.from_numpy(frames).permute(0, 1, 4, 2, 3)


def move_frames(frames, device):
    # Transfer compact bytes before expanding to float on the accelerator.
    result = frames.to(device=device).to(dtype=torch.float32)
    return result.div_(255) if frames.dtype == torch.uint8 else result


def device_frames(frames):
    return move_frames(frame_tensor(frames), "cuda")


@torch.no_grad()
def encode_blocks(model, video):
    state = None
    blocks = []
    device = model.words.weight.device
    is_present = torch.ones(len(video), device=device, dtype=torch.bool)
    no_audio = ~is_present
    source_spec = VideoSpec.from_frames(video)
    spec = source_spec if model.config.adaptive_resolution else None
    for frames in video.split(video_chunk_blocks(source_spec.grid, PARALLEL_BLOCKS) * FRAMES, dim=1):
        latents, state = model.video.encode_blocks(move_frames(frames, device), state)
        missing_audio = latents.new_zeros(len(video), 2, model.config.latent)
        blocks.extend(Block(latent, missing_audio, no_audio, is_present, spec) for latent in latents.unbind(dim=1))
    return blocks


def states_for(model, ids, blocks, *, sample_posterior=False, complete_video=None):
    hidden, kl, end = model.video_teacher_states(
        ids, blocks[0].spec or "landscape", blocks, sample_posterior=sample_posterior, complete_video=complete_video,
    )
    return hidden[0], kl[0], end


def selected_mean(model, hidden, target, with_loss=True):
    distribution = model.heads(hidden[None], target.video.shape[1:3])
    if with_loss:
        loss, predicted = block_likelihood(distribution, target, target.has_video)
        return loss, predicted.video
    component = distribution.logits.argmax(-1)
    return distribution.video_mean[0, component].reshape_as(target.video)


def visual_likelihood(model, hidden, targets):
    mean, scale = model.heads.predict_video(hidden, targets.shape[1:3])
    # All visual components have the same distribution and there is no audio target.
    # Marginalizing the mixture therefore leaves this single diagonal Gaussian.
    mse = (targets.float() - mean.float()).square().mean(dim=(1, 2, 3))
    scale = scale.flatten()
    return 0.5 * mse / scale.square() + scale.log() + 0.5 * math.log(2 * math.pi), mean


def training_loss(model, ids, frames, pixel_start, pixel_count, context_blocks=CONTEXT_BLOCKS,
                  complete_video=None):
    blocks = encode_blocks(model, frames)
    hidden, kl, end = model.video_teacher_states(
        ids, "landscape", blocks, sample_posterior=True, complete_video=complete_video,
    )
    batch = frames.size(0)
    losses = []
    predictions = []
    pixel_end = pixel_start + pixel_count
    for start, stop, pixels_enabled in ((context_blocks, pixel_start, False), (pixel_start, pixel_end, True),
                                        (pixel_end, len(blocks), False)):
        for index in range(start, stop, PARALLEL_BLOCKS):
            end_index = min(stop, index + PARALLEL_BLOCKS)
            target = torch.cat([block.video for block in blocks[index:end_index]])
            conditions = hidden[:, index:end_index].transpose(0, 1).flatten(0, 1)
            loss, mean = checkpoint(visual_likelihood, model, conditions, target, use_reentrant=False)
            losses.append(loss)
            if pixels_enabled:
                predictions.extend(mean.split(batch, dim=0))
    losses = torch.cat(losses)
    latent = losses.mean()
    state = None
    if pixel_start:
        with torch.no_grad():
            _, state = model.video.decode(blocks[pixel_start - 1].video, None)
    pictures = []
    for prediction in predictions:
        picture, state = model.video.decode(prediction, state)
        pictures.append(picture)
    prediction = torch.cat(pictures, dim=1)
    truth = move_frames(frames[:, pixel_start * FRAMES:(pixel_start + pixel_count) * FRAMES], prediction.device)
    pixels = F.l1_loss(prediction, truth)
    temporal = F.l1_loss(prediction.diff(dim=1), truth.diff(dim=1))
    video_kl = kl[:, context_blocks:].mean()
    if complete_video is not None:
        end = end * complete_video.float().mean() / (len(blocks) - context_blocks)
    total = latent + 0.5 * pixels + 0.25 * temporal + 0.01 * video_kl + end
    return total, latent, pixels, temporal, video_kl, end


def psnr(prediction, truth):
    return float(-10 * (prediction.clamp(0, 1).float() - truth.float()).square().mean().clamp_min(1e-12).log10())


def save_preview(directory, name, panels):
    labels = ("Source", "Reconstruction", "True history", "Free rollout")
    host = [(frames.clamp(0, 1)[0].permute(0, 2, 3, 1) * 255).round().byte().cpu().numpy()
            for frames in panels]
    mp4 = directory / f"{name}.mp4"
    height, width = host[0].shape[1:3]
    with av.open(str(mp4), mode="w") as output:
        stream = output.add_stream("libx264", rate=FPS)
        stream.width, stream.height = width * len(panels), height
        stream.pix_fmt = "yuv444p" if stream.width % 2 or height % 2 else "yuv420p"
        for frames in zip(*host, strict=True):
            canvas = Image.fromarray(np.concatenate(frames, axis=1))
            draw = ImageDraw.Draw(canvas)
            for i, label in enumerate(labels):
                x = i * width + 10
                draw.rectangle((x - 5, 5, x + len(label) * 7, 22), fill="black")
                draw.text((x, 7), label, fill="white")
            for packet in stream.encode(av.VideoFrame.from_ndarray(np.asarray(canvas), format="rgb24")):
                output.mux(packet)
        for packet in stream.encode():
            output.mux(packet)
    gif = directory / f"{name}.gif"
    previews = []
    for n in range(0, len(host[0]), 3):
        canvas = Image.fromarray(np.concatenate([item[n] for item in host], axis=1)).resize((1024, 144))
        draw = ImageDraw.Draw(canvas)
        for i, label in enumerate(labels):
            draw.text((i * 256 + 5, 6), label, fill="white", stroke_width=1, stroke_fill="black")
        previews.append(canvas)
    previews[0].save(gif, append_images=previews[1:], save_all=True, duration=125, loop=0)
    return gif


@torch.inference_mode()
def validation(model, ids, directory, records, output, run, step, *, max_edge=None, sample_indices=None):
    model.eval()
    metrics = []
    flow = model.config.visual_head == "flow"
    context_blocks = 1 if flow else 2
    for sample, record in enumerate(records[:3]):
        if sample_indices is not None and sample not in sample_indices:
            continue
        count = 24 * FRAMES + 1 if flow else 26 * FRAMES
        start = max(0, (record["used_frames"] - count) // (3 * FRAMES)) * FRAMES
        rgb = device_frames(read_frames(directory / record["file"], start, count,
                                        native=model.config.adaptive_resolution, max_edge=max_edge))
        if flow:
            rgb = torch.cat((rgb[:, :1].expand(-1, FRAMES, -1, -1, -1), rgb[:, 1:]), dim=1)
        teacher_rng = torch.Generator(device=rgb.device).manual_seed(sample)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            targets = encode_blocks(model, rgb)
            hidden, _, _ = states_for(model, ids, targets)
            state = CodecState()
            reconstruction, true_history = [], []
            for i, target in enumerate(targets):
                decoded, _, state = model.decode(target, state, True, audio_enabled=False)
                reconstruction.append(decoded)
            memory = None
            if flow and model.config.flow_spatial_attention:
                attention = model.heads.flow.condition.spatial_attention
                memory = attention.prepare((targets[0].video,)).join(
                    attention.prepare(tuple(block.video for block in targets), video_start=0))
            state = CodecState()
            for i, target in enumerate(targets):
                if i < context_blocks:
                    latent = target.video
                elif flow:
                    latent = model.heads.flow.sample(hidden[i:i + 1], target.video.shape[1:3],
                                                     reference=targets[0].video,
                                                     previous=targets[i - 1].video if i else None,
                                                     spatial_memory=memory,
                                                     spatial_before=hidden.new_tensor([i], dtype=torch.long),
                                                     generator=teacher_rng)
                else:
                    latent = selected_mean(model, hidden[i], target, with_loss=False)
                predicted = Block(latent, target.audio, target.has_audio, spec=target.spec)
                decoded, _, state = model.decode(predicted, state, True, audio_enabled=False)
                true_history.append(decoded)
            generated = [frames for frames, _ in model.generate(
                ids, targets[0].spec or "landscape", len(targets) - context_blocks, reference=targets[:context_blocks],
                high_resolution=True, audio_enabled=False, temperature=1 if flow else 0,
                generator=torch.Generator(device=rgb.device).manual_seed(sample) if flow else None,
            )]
        context_frames = context_blocks * FRAMES
        reconstruction = torch.cat(reconstruction[context_blocks:], 1)
        true_history = torch.cat(true_history[context_blocks:], 1)
        generated = torch.cat(generated, 1)
        target = rgb[:, context_frames:]
        last = rgb[:, context_frames - 1:context_frames].expand_as(target)
        motion = target.diff(dim=1)
        active = motion.abs().mean(dim=2, keepdim=True) > 0.03
        denom = active.sum().clamp_min(1)
        generated_motion = generated.float().diff(dim=1)
        ratio = float((generated_motion.abs() * active).sum() / (motion.abs() * active).sum().clamp_min(1e-8))
        boundary = (torch.arange(1, target.size(1), device=target.device) % FRAMES) == 0
        seam_error = (generated_motion - motion).abs().mean(dim=(0, 2, 3, 4))
        item = {
            "codec_psnr": psnr(reconstruction, target), "true_history_psnr": psnr(true_history, target),
            "rollout_psnr": psnr(generated, target), "last_frame_psnr": psnr(last, target),
            "rollout_motion_ratio": ratio, "block_boundary_l1": float(seam_error[boundary].mean()),
            "within_block_l1": float(seam_error[~boundary].mean()),
            "moving_pixel_l1": float(((generated_motion - motion).abs() * active).sum() / (3 * denom)),
        }
        preview = save_preview(output, f"validation-{step}-{sample}",
                               (target, reconstruction, true_history, generated))
        if run is not None:
            run.log({f"samples/{sample}": swanlab.Video(str(preview), caption=record["id"])}, step=step)
            print(json.dumps({"validation_step": step, "sample": sample, **item}), flush=True)
        metrics.append(item)
    model.train()
    if sample_indices is not None:
        return metrics
    summary = {key: sum(item[key] for item in metrics) / len(metrics) for key in metrics[0]}
    if run is not None:
        run.log({f"validation/{key}": value for key, value in summary.items()}, step=step)
    (output / "validation.json").write_text(json.dumps({"step": step, "mean": summary, "samples": metrics}, indent=2))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    duration = parser.add_mutually_exclusive_group()
    duration.add_argument("--steps", type=int)
    duration.add_argument("--epochs", type=int)
    parser.add_argument("--blocks", type=int, default=64)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--frame-cache", type=Path)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--warmup-updates", type=int, default=100)
    parser.add_argument("--restart-warmup", action="store_true")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--codec-checkpoint", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--online-curves", action="store_true")
    parser.add_argument("--run-id")
    args = parser.parse_args()
    if args.steps is None and args.epochs is None:
        args.steps = 100
    if args.blocks < 4 or args.grad_accum < 1 or (args.epochs or args.steps or 0) < 1:
        parser.error("at least 4 blocks, one step and one window per optimizer update are required")
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0 or args.warmup_updates < 0:
        parser.error("learning rate must be positive and warmup updates must be nonnegative")
    if args.restart_warmup and not args.resume:
        parser.error("--restart-warmup requires --resume")
    if args.resume and args.epochs is None:
        parser.error("--resume requires --epochs")
    if args.online_curves and not args.run_id:
        parser.error("--online-curves requires a stable --run-id")
    manifest = json.loads(args.manifest.read_text())
    directory = args.manifest.parent
    train = [r for r in manifest["train"] if r["used_frames"] >= (1 if args.epochs else args.blocks) * FRAMES]
    validation_records = [r for r in manifest["validation"] if r["used_frames"] >= 26 * FRAMES]
    if not train or not validation_records or {r["id"] for r in train} & {r["id"] for r in validation_records}:
        raise ValueError("expected nonempty, disjoint train and validation recordings")
    args.output.mkdir(parents=True, exist_ok=args.resume)
    if args.frame_cache is not None:
        args.frame_cache.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("high")
    rng = random.Random(args.seed)
    config = Config()
    with torch.device("cuda"):
        model = ShiyanVideo(config)
    if args.codec_checkpoint and not args.resume:
        source = torch.load(args.codec_checkpoint, map_location="cpu", weights_only=True, mmap=True)["model"]
        for name in ("video", "audio"):
            state = {key.removeprefix(name + "."): value
                     for key, value in source.items() if key.startswith(name + ".")}
            getattr(model, name).load_state_dict(state)
        del state, source
    model.layers.to(dtype=torch.bfloat16)
    for frozen in (model.video, model.audio, model.heads.audio, model.words):
        frozen.requires_grad_(False)
    params = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.learning_rate, fused=True)
    ids = torch.empty((1, 0), dtype=torch.long, device="cuda")
    windows = epoch_windows(train, directory, args.blocks) if args.epochs else None
    steps = len(windows) * args.epochs if windows else args.steps
    model_signature = asdict(config)
    if not config.flow_previous_grid:
        model_signature.pop("flow_previous_grid")
    if not config.flow_spatial_attention:
        model_signature.pop("flow_spatial_attention")
    if not config.flow_cnn_spatial_layer:
        model_signature.pop("flow_cnn_spatial_layer")
    signature = {"model": model_signature, "blocks": args.blocks, "seed": args.seed,
                 "manifest": str(args.manifest.resolve()), "steps_per_epoch": len(windows) if windows else None}
    completed = 0
    optimizer_updates = 0
    warmup_start = 0
    prior_elapsed = 0.0
    checkpoint_path = args.output / "checkpoint.pt"
    records_path = args.output / "train.jsonl"
    if args.resume:
        state = torch.load(checkpoint_path, map_location="cpu", weights_only=True, mmap=True)
        if state["signature"] != signature or state["step"] > steps:
            raise ValueError("checkpoint does not match this training schedule")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["rng"])
        torch.cuda.set_rng_state(state["cuda_rng"])
        completed = state["step"]
        optimizer_updates = state.get("optimizer_updates", completed)
        warmup_start = optimizer_updates if args.restart_warmup else state.get("warmup_start", 0)
        prior_elapsed = state["elapsed"]
        del state
        lines = records_path.read_text().splitlines()
        kept = [line for line in lines if json.loads(line)["step"] <= completed]
        if len(kept) != completed:
            raise ValueError("training journal does not match the checkpoint")
        if len(lines) != len(kept):
            journal = records_path.with_suffix(".resume")
            journal.write_text("\n".join(kept) + "\n")
            journal.replace(records_path)
    label = f"lack-dev3-spatial-pooling-{args.epochs}epochs" if args.epochs else f"lack-dev3-{steps}-steps"
    online = {"mode": "online", "public": False, "on_online_error": "offline", "id": args.run_id,
              "resume": "allow"} if args.online_curves else {"mode": "local"}
    local_config = {"model": asdict(config), "window_blocks": args.blocks, "steps": steps,
                    "epochs": args.epochs, "steps_per_epoch": signature["steps_per_epoch"],
                    "micro_batch_size": 1, "grad_accum": args.grad_accum,
                    "learning_rate": args.learning_rate, "warmup_updates": args.warmup_updates,
                    "warmup_start_update": warmup_start,
                    "resumed_from_step": completed, "resumed_from_optimizer_updates": optimizer_updates,
                    "parameter_count": sum(p.numel() for p in model.parameters()),
                    "trainable_parameters": sum(p.numel() for p in params),
                    "train_frames": sum(r["used_frames"] for r in train),
                    "validation_frames": sum(r["used_frames"] for r in validation_records),
                    "seed": args.seed, "modality": "video only"}
    (args.output / "training-config.json").write_text(json.dumps(local_config, indent=2))
    run = swanlab.init(project="shiyan-video", group="ikea-topview-video-ar", **online,
                      log_dir=str(args.output / "swanlog"), name=label,
                      config=None if args.online_curves else local_config)
    torch.cuda.reset_peak_memory_stats()

    def jobs():
        if windows:
            for epoch in range(completed // len(windows) + 1, args.epochs + 1):
                order = list(windows)
                random.Random(args.seed + epoch).shuffle(order)
                yield from ((epoch, window) for window in order)
        else:
            for _ in range(steps):
                recording = rng.choice(train)
                available = (recording["used_frames"] - args.blocks * FRAMES) // FRAMES
                start = rng.randint(0, available) * FRAMES
                yield None, (directory / recording["file"], start, args.blocks * FRAMES, CONTEXT_BLOCKS, False)

    def save_checkpoint(step, elapsed):
        temporary = checkpoint_path.with_suffix(".tmp")
        payload = {"model": model.state_dict(), "config": asdict(config), "step": step,
                   "optimizer_updates": optimizer_updates, "warmup_start": warmup_start}
        if windows:
            payload.update(signature=signature, optimizer=optimizer.state_dict(), elapsed=elapsed,
                           rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state())
        torch.save(payload, temporary)
        temporary.replace(checkpoint_path)

    started = time.perf_counter() - prior_elapsed
    steps_per_epoch = len(windows) if windows else steps
    pending_jobs = iter(jobs())
    with ThreadPoolExecutor(max_workers=1) as reader, records_path.open("a", buffering=1) as records:
        def prefetch():
            entry = next(pending_jobs, None)
            if entry is None:
                return None
            epoch, (path, start, length, context, complete) = entry
            pending = reader.submit(cached_frames, args.frame_cache, path, start, length)
            return epoch, path, start, length, context, complete, pending

        job = prefetch()
        for step in range(completed + 1, steps + 1):
            step_start = time.perf_counter()
            epoch_step = (step - 1) % steps_per_epoch
            accumulation_pos = epoch_step % args.grad_accum
            accumulation_size = min(args.grad_accum, steps_per_epoch - (epoch_step - accumulation_pos))
            epoch, path, start_frame, length, context, complete, pending = job
            host_frames = pending.result()
            data_wait = time.perf_counter() - step_start
            frames = device_frames(host_frames)
            job = prefetch()
            block_count = length // FRAMES
            pixel_count = min(2, block_count - context)
            pixel_start = random.Random(args.seed + step).randint(context, block_count - pixel_count)
            end_target = torch.ones(1, device="cuda", dtype=torch.bool) if complete else None
            if accumulation_pos == 0:
                optimizer.zero_grad(set_to_none=True)
                warmup = min(1.0, (optimizer_updates - warmup_start + 1) / max(1, args.warmup_updates))
                for group in optimizer.param_groups:
                    group["lr"] = args.learning_rate * warmup
            with torch.autocast("cuda", dtype=torch.bfloat16):
                total, latent, pixels, temporal, video_kl, video_end = training_loss(
                    model, ids, frames, pixel_start, pixel_count, context, end_target,
                )
            values = [float(value.detach()) for value in (total, latent, pixels, temporal, video_kl, video_end)]
            if not all(math.isfinite(value) for value in values):
                raise RuntimeError(f"nonfinite loss at step {step}")
            (total / accumulation_size).backward()
            if accumulation_pos + 1 == accumulation_size:
                torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
                optimizer.step()
                optimizer_updates += 1
            elapsed = time.perf_counter() - step_start
            stats = {"loss": values[0], "latent_loss": values[1], "pixel_l1": values[2],
                     "temporal_l1": values[3], "video_kl": values[4], "video_end_loss": values[5],
                     "blocks_per_second": (block_count - context) / elapsed,
                     "step_seconds": elapsed, "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
                     "peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
                     "elapsed_seconds": time.perf_counter() - started,
                     "data_wait_seconds": data_wait,
                     "learning_rate": optimizer.param_groups[0]["lr"],
                     "optimizer_updates": optimizer_updates, "effective_batch_size": accumulation_size}
            if epoch:
                stats["epoch"] = epoch
                stats["epoch_progress"] = step / len(windows)
            records.write(json.dumps({"step": step, "recording": path.stem, "target_blocks": block_count - context,
                                      "start_frame": start_frame, **stats}) + "\n")
            run.log({f"train/{key}": value for key, value in stats.items()}, step=step)
            if step in {1, steps} or step % 10 == 0:
                print(json.dumps({"step": step, **stats}), flush=True)
            if step == steps or (windows and step % len(windows) == 0):
                save_checkpoint(step, stats["elapsed_seconds"])
                if step == steps or epoch == 1 or (epoch and epoch % 5 == 0):
                    validation(model, ids, directory, validation_records, args.output,
                               None if args.online_curves else run, step)
    swanlab.finish()


if __name__ == "__main__":
    main()
