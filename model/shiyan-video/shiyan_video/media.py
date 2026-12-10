"""FFmpeg input preparation and a local MP4 adapter for streamed blocks."""

import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from .model import BASE_SIZES, FPS, FRAMES, SAMPLES, SAMPLE_RATE, VideoSpec


def probe_video_spec(path: Path) -> VideoSpec:
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=width,height:stream_side_data=rotation", "-of", "json", str(path)],
        check=True, capture_output=True, text=True,
    )
    streams = json.loads(probe.stdout)["streams"]
    if not streams:
        raise ValueError(f"no video track in {path}")
    stream = streams[0]
    width, height = stream["width"], stream["height"]
    rotation = next((item["rotation"] for item in stream.get("side_data_list", ())
                     if "rotation" in item), 0)
    turns = round(rotation / 90) % 4
    if turns % 2:
        width, height = height, width
    return VideoSpec(width, height)


def read_clip(path: Path, aspect: str | VideoSpec, blocks: int, *, video_only=False, track_video_end=False):
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "stream=codec_type", "-of", "json", str(path)],
        check=True, capture_output=True, text=True,
    )
    tracks = {stream["codec_type"] for stream in json.loads(probe.stdout)["streams"]}
    if isinstance(aspect, VideoSpec):
        width, height = aspect.width, aspect.height
    else:
        height, width = (size * 2 for size in BASE_SIZES[aspect])
    frame_count = blocks * FRAMES
    sample_count = blocks * SAMPLES
    duration = str(frame_count / FPS)
    video = torch.zeros(frame_count, 3, height, width)
    audio = torch.zeros(sample_count)
    video_mask = torch.zeros(frame_count, dtype=torch.bool)
    audio_mask = torch.zeros(sample_count, dtype=torch.bool)
    complete_video = False
    with TemporaryDirectory(prefix="shiyan-video-input-") as temporary:
        raw_video = Path(temporary) / "video.rgb"
        raw_audio = Path(temporary) / "audio.f32"
        command = ["ffmpeg", "-nostdin", "-v", "error", "-i", str(path)]
        if "video" in tracks:
            transform = (f"fps={FPS}:start_time=0,scale={width}:{height}:"
                         "force_original_aspect_ratio=increase,crop="
                         f"{width}:{height}:exact=1,setsar=1")
            command += ["-map", "0:v:0", "-vf", transform, "-frames:v", str(frame_count + track_video_end),
                        "-pix_fmt", "rgb24", "-threads:v", "1", "-f", "rawvideo", str(raw_video)]
        if "audio" in tracks and not video_only:
            command += ["-map", "0:a:0", "-af", f"aresample={SAMPLE_RATE}:async=1:first_pts=0",
                        "-t", duration, "-ac", "1", "-f", "f32le", str(raw_audio)]
        if not tracks.intersection({"video"} if video_only else {"video", "audio"}):
            raise ValueError(f"no audio or video track in {path}")
        subprocess.run(command, check=True)
        if raw_video.exists() and (data := raw_video.read_bytes()):
            frames = torch.frombuffer(bytearray(data), dtype=torch.uint8).reshape(-1, height, width, 3)
            complete_video = len(frames) <= frame_count
            frames = frames[:frame_count]
            length = len(frames)
            video[:length] = frames.permute(0, 3, 1, 2).float() / 255
            video[length:] = video[length - 1].clone()
            video_mask[:length] = True
        if raw_audio.exists() and (data := raw_audio.read_bytes()):
            samples = torch.frombuffer(bytearray(data), dtype=torch.float32)[:sample_count]
            audio[:len(samples)] = samples
            audio_mask[:len(samples)] = True
    if not (video_mask.any() or audio_mask.any()):
        raise ValueError(f"no decodable samples in {path}")
    tensors = (video[None], audio[None], video_mask[None], audio_mask[None])
    return (*tensors, torch.tensor([complete_video])) if track_video_end else tensors


def write_mp4(path: Path, frames: torch.Tensor, audio: torch.Tensor | None):
    """Package already decoded frames and samples, without changing their timestamps."""
    height, width = frames.shape[1:3]
    with TemporaryDirectory(prefix="shiyan-video-output-") as temporary:
        rgb_path = Path(temporary) / "video.rgb"
        pcm_path = Path(temporary) / "audio.f32"
        rgb_path.write_bytes(frames.contiguous().numpy().tobytes())
        command = [
            "ffmpeg", "-nostdin", "-n", "-v", "error",
            "-f", "rawvideo", "-pixel_format", "rgb24", "-video_size", f"{width}x{height}",
            "-framerate", str(FPS), "-i", str(rgb_path),
        ]
        if audio is not None:
            pcm_path.write_bytes(audio.contiguous().numpy().tobytes())
            command += ["-f", "f32le", "-ar", str(SAMPLE_RATE), "-ac", "1", "-i", str(pcm_path),
                        "-c:a", "aac"]
        command += [
            "-c:v", "libx264", "-pix_fmt", "yuv444p" if (width % 2 or height % 2) else "yuv420p",
            "-movie_timescale", str(SAMPLE_RATE), "-movflags", "+faststart", str(path),
        ]
        subprocess.run(command, check=True)
