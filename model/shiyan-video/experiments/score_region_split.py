"""Stream original recordings to measure complete-split error for true-history reconstruction."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from patch_motion import PatchMotion
from pretrain_visual import read_frames
from region_codec import RegionCodec
from score_sharp_packet import DisplayCodec, rgba
from train_region_codec import receive, transmit


def score_recording(path, frames, net, codec):
    total = np.zeros(7, dtype=np.float64)
    blocks = frames // 4
    for first in range(1, blocks, 16):
        count = min(16, blocks - first)
        raw = read_frames(
            path, (first - 1) * 4, (count + 1) * 4, native=True, max_edge=1024
        )
        for j in range(count):
            prev, cur = raw[4 * j : 4 * j + 4], raw[4 * j + 4 : 4 * j + 8]
            hist_tensor = (
                torch.as_tensor(prev, device="cuda").permute(0, 3, 1, 2).float() / 255
            )
            grid = codec.codec.encode_blocks(hist_tensor[None])[0][0]
            hist = rgba(codec.decode(grid, False))
            if isinstance(net, PatchMotion):
                wire = net.encode(cur, hist)
                pred = codec.project(net.decode(wire, hist))
            else:
                wire = transmit(net, hist, cur)
                recon = receive(net, hist, wire)
                pred = codec.decode(codec.codec.encode_blocks(recon[None])[0][0])
            truth = (
                torch.as_tensor(cur, device="cuda").permute(0, 3, 1, 2).float() / 255
            )
            direct = codec.decode(codec.codec.encode_blocks(truth[None])[0][0])
            mask = truth.mean(1).diff(dim=0).abs() >= 5 / 255
            outputs = [pred, direct]
            vals = [mask.sum(), truth.shape[0] * truth.shape[-2] * truth.shape[-1]]
            for out in outputs:
                errors = (out - truth).square().mean(1)
                vals.extend((errors[1:][mask].double().sum(), errors.double().sum()))
            total += np.asarray([float(v) for v in (*vals, len(wire))])
    return dict(
        blocks=blocks - 1,
        active_pixels=int(total[0]),
        pixels=int(total[1]),
        pred_motion_sse=total[2],
        pred_sse=total[3],
        codec_motion_sse=total[4],
        codec_sse=total[5],
        bytes=int(total[6]),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "codec", "weights", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--split", choices=["train", "validation"], required=True)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument(
        "--patch-motion",
        action="store_true",
        help="Score native history patches and DCT residuals; the neural weights argument is unused.",
    )
    a = p.parse_args()
    a.output.mkdir(exist_ok=True, parents=True)
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    codec = DisplayCodec(a.codec, "cuda")
    if a.patch_motion:
        net = PatchMotion()
    else:
        net = RegionCodec().cuda().eval()
        net.load_state_dict(
            torch.load(a.weights, map_location="cpu", weights_only=True)
        )
    files = json.loads(a.manifest.read_text())[a.split]
    with torch.inference_mode():
        for record in files[a.shard :: a.shards]:
            path = a.manifest.parent / record["file"]
            result = score_recording(path, record["used_frames"], net, codec)
            (a.output / (path.stem + ".json")).write_text(json.dumps(result))
            print(path.name, result["blocks"], flush=True)


if __name__ == "__main__":
    main()
