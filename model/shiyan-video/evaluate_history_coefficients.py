"""Score the 2048-amplitude history reference on specified native-frame hand crops."""

import argparse
import json
from pathlib import Path

import torch

from hand_reference import score_hand
from pretrain_visual import read_frames
from shiyan_video import history_coefficients
from shiyan_video.model import Config, DetailVideoCodec


@torch.inference_mode()
def evaluate(
    codec,
    video_dir,
    spec,
    directory,
    edge,
    motion_token=False,
    motion_keyframe=False,
    cold_start=False,
):
    path = video_dir / spec["file"]
    start = spec["first_frame"]
    if start % 4:
        raise ValueError("reference clip must start on a four-frame block boundary")
    warm = 0 if cold_start else min(8, start)
    raw = read_frames(path, start - warm, 72 + warm, native=True, max_edge=edge)
    frames = torch.from_numpy(raw).permute(0, 3, 1, 2).float() / 255
    grids, state = [], None
    for block in frames.split(4):
        g, state = codec.encode_blocks(block[None], state)
        grids.append(g[:, 0])
    zeros = torch.zeros_like(grids[0])
    grids = [zeros] * ((8 - warm) // 4) + grids
    results = []
    for closed in (False, True):
        older, previous = grids[:2]
        original, direct, prediction = [], [], []
        for index in range(2, len(grids)):
            current = grids[index]
            pixels = frames[warm + 4 * (index - 2) : warm + 4 * (index - 1)]
            if motion_token:
                from shiyan_video.motion_token import MotionPacket

                keyframe = motion_keyframe and not warm and index == 2
                encoder = MotionPacket(previous, older, codec, first_keyframe=keyframe)
                token = encoder.encode(current, pixels[None])
                restored = MotionPacket(
                    previous, older, codec, first_keyframe=keyframe
                ).decode(token)
            else:
                token = history_coefficients.encode(current, previous, older)
                restored = history_coefficients.decode(token, previous, older)
            original.append(pixels)
            for dest, latent, prev in (
                (direct, current, grids[index - 1]),
                (prediction, restored, previous),
            ):
                tail = codec.decoder_state_from_tail(prev)
                if index == 2 and not warm:
                    tail.zero_()
                dest.append(codec.decode_blocks(latent[:, None], tail)[0][0])
            older, previous = previous, restored if closed else current
        scores = score_hand(
            spec,
            path,
            start,
            [torch.cat(seq) for seq in (original, direct, prediction)],
            directory / f"pack-{spec['pack']}-closed-{int(closed)}",
        )
        results.append(dict(pack=spec["pack"], closed_loop=closed, **scores))
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("video_dir", type=Path)
    p.add_argument("codec", type=Path)
    p.add_argument("panels", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--edge", type=int, default=1024)
    p.add_argument(
        "--frame-basis", type=Path, help="evaluate the fitted per-frame spatial codec"
    )
    p.add_argument(
        "--motion-token",
        action="store_true",
        help="encode displacement explicitly in the 2048-float token",
    )
    p.add_argument(
        "--motion-keyframe",
        action="store_true",
        help="use a history-independent first token when needed",
    )
    p.add_argument(
        "--cold-start",
        action="store_true",
        help="start the clip without either preceding grid",
    )
    args = p.parse_args()
    if args.motion_keyframe:
        args.motion_token = True
    if args.motion_token and not args.frame_basis:
        p.error("--motion-token requires --frame-basis")
    torch.set_num_threads(4)
    if args.frame_basis:
        from shiyan_video.spatial_codec import FrameSpatialCodec

        model = FrameSpatialCodec(
            torch.load(args.frame_basis, weights_only=True, map_location="cpu")
        ).eval()
    else:
        weights = torch.load(
            args.codec, mmap=True, weights_only=True, map_location="cpu"
        )
        model = DetailVideoCodec(Config.from_checkpoint(weights["config"])).eval()
        model.load_state_dict(
            {
                k.removeprefix("video."): v
                for k, v in weights["model"].items()
                if k.startswith("video.")
            }
        )
        del weights
    args.output.mkdir(parents=True, exist_ok=True)
    rows = []
    for spec in json.loads(args.panels.read_text()):
        rows.extend(
            evaluate(
                model,
                args.video_dir,
                spec,
                args.output,
                args.edge,
                args.motion_token,
                args.motion_keyframe,
                args.cold_start,
            )
        )
    (args.output / "metrics.json").write_text(json.dumps(rows, indent=2))
    print(json.dumps(rows), flush=True)


if __name__ == "__main__":
    main()
