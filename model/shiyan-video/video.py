"""Train, generate or benchmark Shiyan Video using local assets."""

import argparse
import json
import statistics
import time
from dataclasses import asdict
from pathlib import Path

import torch

from shiyan_video.media import probe_video_spec, read_clip, write_mp4
from shiyan_video.model import BASE_SIZES, FPS, FRAMES, VIDEO_MARKERS, CodecState, Config, ShiyanVideo, VideoSpec
from shiyan_video.training import av_losses


def build_model(args):
    checkpoint = None
    if args.checkpoint:
        checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True, mmap=True)
    config = Config.from_checkpoint(checkpoint["config"]) if checkpoint else (
        Config.small() if args.small else Config()
    )
    with torch.device(args.device):
        model = ShiyanVideo(config)
    if checkpoint:
        model.load_state_dict(checkpoint["model"])
    return model.to(dtype=getattr(torch, args.dtype))


def tokenize(text, args, model):
    if args.tokenizer:
        from tokenizers import Tokenizer

        tokenizer = Tokenizer.from_file(str(args.tokenizer))
        if model.config.detail_video and model.config.input_motion:
            if any(tokenizer.token_to_id(token) != expected for token, expected in VIDEO_MARKERS):
                raise ValueError("the tokenizer must use Shiyan's original video marker IDs")
        tokens = tokenizer.encode(text).ids if text else []
    elif text:
        raise ValueError("--tokenizer is required for a text prompt")
    else:
        tokens = []
    if tokens and max(tokens) >= model.config.vocab_size:
        raise ValueError("token ID exceeds the model vocabulary")
    return torch.tensor([tokens], dtype=torch.long, device=args.device)


def host_block(video, audio):
    frames = video[0].mul(255).round().to(torch.uint8).permute(0, 2, 3, 1).contiguous().cpu()
    return frames, audio[0].float().cpu()


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def bench(args, model):
    if args.blocks < 1 or args.runs < 1 or args.warmup < 0 or args.prompt_tokens < 0:
        raise ValueError("blocks and runs must be positive; warmup and prompt length must be nonnegative")
    model.eval()
    prompt = torch.randint(model.config.vocab_size, (1, args.prompt_tokens), device=args.device)
    cases = BASE_SIZES if args.aspect == "all" else (args.aspect,)
    print(json.dumps({
        "parameters": sum(p.numel() for p in model.parameters()), "device": str(args.device),
        "hardware": torch.cuda.get_device_name(args.device) if args.device.type == "cuda" else str(args.device),
        "torch": torch.__version__, "dtype": args.dtype, "checkpoint": bool(args.checkpoint),
        "warmup_runs": args.warmup, "measured_runs": args.runs, "prompt_tokens": args.prompt_tokens,
    }), flush=True)
    for aspect in cases:
        modes = (False, True) if args.mode == "both" else (args.mode == "high",)
        for high in modes:
            first, total, block_times = [], [], []
            if args.device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(args.device)
            for run in range(args.warmup + args.runs):
                sync(args.device)
                start = previous = time.perf_counter()
                for index, (video, audio) in enumerate(
                    model.generate(prompt, aspect, args.blocks, high_resolution=high)
                ):
                    frames, _ = host_block(video, audio)
                    now = time.perf_counter()
                    if run >= args.warmup:
                        if index == 0:
                            first.append((now - start) * 1000)
                        else:
                            block_times.append((now - previous) * 1000)
                    previous = now
                if run >= args.warmup:
                    total.append((previous - start) * 1000)
            latency = statistics.median(total)
            result = {
                "aspect": aspect, "mode": "high" if high else "base",
                "resolution": f"{frames.shape[2]}x{frames.shape[1]}",
                "blocks": args.blocks, "video_seconds": args.blocks * FRAMES / FPS,
                "first_block_ms": round(statistics.median(first), 2),
                "median_ms": round(latency, 2), "min_ms": round(min(total), 2),
                "max_ms": round(max(total), 2),
                "median_later_block_ms": round(statistics.median(block_times), 2) if block_times else None,
                "later_block_p95_ms": round(sorted(block_times)[(len(block_times) * 95 - 1) // 100], 2)
                if block_times else None,
            }
            if args.device.type == "cuda":
                result["peak_allocated_mib"] = round(torch.cuda.max_memory_allocated(args.device) / 2**20, 1)
            print(json.dumps(result), flush=True)


@torch.inference_mode()
def generate(args, model):
    model.eval()
    tokens = tokenize(args.prompt, args, model)
    aspect = args.aspect or ("auto" if model.config.adaptive_resolution else "landscape")
    if args.size:
        aspect = VideoSpec(*args.size)
    elif aspect == "auto":
        aspect = probe_video_spec(args.reference) if args.reference else model.select_video_spec(tokens)
    elif model.config.adaptive_resolution:
        height, width = BASE_SIZES[aspect]
        aspect = VideoSpec(2 * width, 2 * height)
    if isinstance(aspect, VideoSpec):
        model.grid_for(aspect)
    reference = None
    if args.reference:
        video, audio, frames, samples = read_clip(args.reference, aspect, 1, video_only=args.video_only)
        if not frames.any():
            raise ValueError("reference must have a visual track")
        visual = model.visual_input(video)
        reference, _ = model.encode(
            visual.to(device=args.device, dtype=getattr(torch, args.dtype)),
            audio.to(device=args.device, dtype=getattr(torch, args.dtype)),
            samples.any(dim=1).to(args.device), CodecState(),
            audio_enabled=not args.video_only,
        )
    parts = [
        host_block(video, audio)
        for video, audio in model.generate(
            tokens, aspect, args.blocks, high_resolution=args.high,
            stochastic=not args.deterministic, reference=reference, temperature=args.temperature,
            audio_enabled=not args.video_only, continue_reference=not args.reference_only,
        )
    ]
    video, audio = zip(*parts, strict=True)
    write_mp4(args.output, torch.cat(video), None if args.video_only else torch.cat(audio))


def train(args, model):
    if args.steps < 1 or args.blocks < 1:
        raise ValueError("steps and blocks must be positive")
    if args.output.exists():
        raise FileExistsError(args.output)
    if args.dtype != "float32":
        raise ValueError("training CLI uses float32 parameters")
    tokens = tokenize(args.prompt, args, model)
    training_text = tokenize(args.text, args, model) if args.text else None
    if training_text is not None and training_text.size(1) < 2:
        raise ValueError("text training needs at least two tokens")
    if not args.clips and training_text is None:
        raise ValueError("provide --clips or --text")
    if args.stage == "codec" and training_text is not None:
        raise ValueError("text training requires the generator or joint stage")
    features = None
    if args.perceptual:
        features = torch.jit.load(str(args.perceptual), map_location=args.device).eval()
        features.requires_grad_(False)
    for encoder in (model.video.encoder, model.video.encoder_filter, model.video.pack_frames,
                    model.audio.encoder, model.audio.encoder_filter):
        encoder.requires_grad_(args.stage == "codec")
    if args.video_only:
        model.audio.requires_grad_(False)
        model.heads.audio.requires_grad_(False)
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=args.lr)
    model.train()
    # Read a clip only when needed so the corpus does not live in host memory.
    for step in range(args.steps):
        optimizer.zero_grad(set_to_none=True)
        if args.clips and (training_text is None or step % 2 == 0):
            sample_index = step if training_text is None else step // 2
            path = args.clips[sample_index % len(args.clips)]
            *data, complete_video = [tensor.to(args.device) for tensor in read_clip(
                path, args.aspect, args.blocks, video_only=args.video_only, track_video_end=True,
            )]
            losses = av_losses(model, tokens, args.aspect, *data, stage=args.stage, features=features,
                               video_only=args.video_only, complete_video=complete_video)
        else:
            losses = {"total": model.text_loss(training_text)}
        losses["total"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        print(json.dumps({"step": step + 1, **{key: float(value.detach()) for key, value in losses.items()}}),
              flush=True)
    torch.save({"config": asdict(model.config), "model": model.state_dict()}, args.output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=torch.device, default=torch.device("cpu"))
    parser.add_argument("--dtype", choices=("float32", "bfloat16", "float16"), default="float32")
    parser.add_argument("--small", action="store_true")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--threads", type=int, default=4)
    commands = parser.add_subparsers(dest="command", required=True)
    benchmark = commands.add_parser("bench")
    benchmark.add_argument("--aspect", choices=(*BASE_SIZES, "all"), default="all")
    benchmark.add_argument("--blocks", type=int, default=12)
    benchmark.add_argument("--runs", type=int, default=7)
    benchmark.add_argument("--warmup", type=int, default=2)
    benchmark.add_argument("--prompt-tokens", type=int, default=32)
    benchmark.add_argument("--mode", choices=("base", "high", "both"), default="both")
    generation = commands.add_parser("generate")
    resolution = generation.add_mutually_exclusive_group()
    resolution.add_argument("--aspect", choices=(*BASE_SIZES, "auto"))
    resolution.add_argument("--size", type=int, nargs=2, metavar=("WIDTH", "HEIGHT"))
    generation.add_argument("--blocks", type=int, default=12)
    generation.add_argument("--prompt", default="")
    generation.add_argument("--reference", type=Path)
    generation.add_argument("--reference-only", action="store_true",
                            help="use the reference for conditioning without continuing its decoder state")
    generation.add_argument("--high", action="store_true")
    generation.add_argument("--deterministic", action="store_true")
    generation.add_argument("--temperature", type=float, default=1.0)
    generation.add_argument("--video-only", action="store_true")
    generation.add_argument("--output", type=Path, required=True)
    fit = commands.add_parser("train")
    fit.add_argument("--stage", choices=("codec", "generator", "joint"), required=True)
    fit.add_argument("--aspect", choices=BASE_SIZES, default="landscape")
    fit.add_argument("--blocks", type=int, default=6)
    fit.add_argument("--clips", nargs="+", type=Path)
    fit.add_argument("--prompt", default="")
    fit.add_argument("--text", default="")
    fit.add_argument("--video-only", action="store_true")
    fit.add_argument("--perceptual", type=Path, help="frozen TorchScript feature extractor accepting NCHW RGB")
    fit.add_argument("--lr", type=float, default=1e-4)
    fit.add_argument("--steps", type=int, default=1)
    fit.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    commands_by_name = {"bench": bench, "generate": generate, "train": train}
    commands_by_name[args.command](args, build_model(args))


if __name__ == "__main__":
    main()
