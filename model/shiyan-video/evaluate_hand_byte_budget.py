"""Measure hand reconstruction with a fixed H.264 payload budget for each four frames."""

import argparse
import io
import json
from fractions import Fraction
from pathlib import Path

import av
import numpy as np
import torch

from hand_reference import score_hand
from pretrain_visual import read_frames


def encoded(block, qp, warm):
    h, w = block.shape[1:3]
    if h % 2 or w % 2:
        block = np.pad(block, ((0, 0), (0, h % 2), (0, w % 2), (0, 0)), mode="edge")
    encoder = av.CodecContext.create("libx264", "w")
    encoder.width = block.shape[2]
    encoder.height = block.shape[1]
    encoder.pix_fmt = "yuv420p"
    encoder.time_base = Fraction(1, 24)
    encoder.thread_count = 1
    encoder.options = {
        "preset": "medium",
        "tune": "zerolatency",
        "qp": str(qp),
        "x264-params": f"bframes=0:rc-lookahead=0:keyint={len(block)}:min-keyint={len(block)}:scenecut=0:repeat-headers=1",
    }
    packets = []
    for index, rgb in enumerate(block):
        frame = av.VideoFrame.from_ndarray(np.ascontiguousarray(rgb), format="rgb24")
        frame.pts = index
        packets.extend(encoder.encode(frame))
    packets.extend(encoder.encode(None))
    assert [packet.pts for packet in packets] == list(range(len(block)))
    return b"".join(bytes(packet) for packet in packets), sum(
        packet.size for packet in packets[warm:]
    )


def encode_with_budget(block, budget, warm):
    lo, hi = 0, 51
    best = None
    while lo <= hi:
        qp = (lo + hi) // 2
        data, cost = encoded(block, qp, warm)
        if cost <= budget:
            best = qp, data, cost
            hi = qp - 1
        else:
            lo = qp + 1
    if best is None:
        raise ValueError("block exceeds byte budget at the coarsest quantization")
    return best


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video_dir", type=Path)
    parser.add_argument("panels", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--edge", type=int, default=1024)
    parser.add_argument("--bytes-per-block", type=int, default=4096)
    parser.add_argument(
        "--warm",
        type=int,
        choices=(0, 4),
        default=0,
        help="supply this many preceding frames to both sides without charging them to the current block",
    )
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(2)
    metrics = []
    for spec in json.loads(args.panels.read_text()):
        path = args.video_dir / spec["file"]
        if spec["first_frame"] < args.warm:
            raise ValueError("the recording contains insufficient warm-up frames")
        frames = read_frames(
            path,
            spec["first_frame"] - args.warm,
            72 + args.warm,
            native=True,
            max_edge=args.edge,
        )
        restored, sizes, quantizers = [], [], []
        for off in range(args.warm, len(frames), 4):
            qp, data, cost = encode_with_budget(
                frames[off - args.warm : off + 4], args.bytes_per_block, args.warm
            )
            with av.open(io.BytesIO(data), format="h264") as video:
                batch = [
                    frame.to_ndarray(format="rgb24") for frame in video.decode(video=0)
                ]
            assert len(batch) == args.warm + 4
            height, width = frames.shape[1:3]
            restored.extend(image[:height, :width] for image in batch[args.warm :])
            sizes.append(cost)
            quantizers.append(qp)
        original, pred = (
            torch.from_numpy(np.asarray(rgb)).permute(0, 3, 1, 2).float() / 255
            for rgb in (frames[args.warm :], restored)
        )
        result = score_hand(
            spec,
            path,
            spec["first_frame"],
            [original, original, pred],
            args.output / f"pack-{spec['pack']}",
        )
        row = dict(
            pack=spec["pack"],
            bytes_per_block=sizes,
            qp=quantizers,
            psnr=result["compressed_native_db"],
            amplitude=result["compressed_motion_amplitude"],
            cosine=result["compressed_motion_cosine"],
        )
        metrics.append(row)
        print(json.dumps(row), flush=True)
    (args.output / "metrics.json").write_text(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
