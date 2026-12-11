"""Run the frozen regional synthesis path and keep its native-grid innovations inside each box."""

import argparse
import json
import shutil
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from scale_local_projection import Corpus, on_gpu
from region_codec import RegionCodec
from scene_regions import crop_frames
from score_sharp_packet import DisplayCodec


def boxes(c):
    # Four BF16 values describe coordinates in units of eight display pixels.
    v = torch.from_numpy(np.array(c.codes[:, :4])).view(torch.bfloat16).float().numpy()
    return np.rint(v * 8).astype(int)


def allocate(c, dest):
    b = boxes(c)
    area = 0
    for row in c.rows:
        roi = b[row["offset"] + 1 : row["offset"] + row["blocks"]]
        area += int(
            np.sum(
                ((roi[:, 2] + 15) // 16 - roi[:, 0] // 16)
                * ((roi[:, 3] + 15) // 16 - roi[:, 1] // 16)
            )
        )
    if (
        shutil.disk_usage(dest.parent).free
        < (area + 1) * 2048 + len(b) * 2304 * 4 + 2**30
    ):
        raise RuntimeError("insufficient temporary RAM for regional synthesis")
    dest.mkdir()
    index = np.lib.format.open_memmap(
        dest / "index.npy", mode="w+", dtype="i4", shape=(len(b), 2304)
    )
    np.lib.format.open_memmap(
        dest / "delta.npy", mode="w+", dtype="u2", shape=(area + 1, 1024)
    )
    offset = 1
    for row in c.rows:
        for i in range(row["offset"] + 1, row["offset"] + row["blocks"]):
            x, y, r, bt = b[i]
            sx = slice(x // 16, (r + 15) // 16)
            sy = slice(y // 16, (bt + 15) // 16)
            count = (sx.stop - sx.start) * (sy.stop - sy.start)
            index[i].reshape(36, 64)[sy, sx] = np.arange(
                offset, offset + count
            ).reshape(sy.stop - sy.start, -1)
            offset += count
    assert offset == area + 1
    print("stored cells", area, "fraction", area / len(b) / 2304, flush=True)


@torch.inference_mode()
def fill(a, c):
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    dc = DisplayCodec(a.root.parent / "cache/decoder.pt", "cuda")
    net = RegionCodec().cuda().eval()
    net.load_state_dict(
        torch.load(a.root / "full-region-epoch/weights.pt", weights_only=True)
    )
    idx = np.load(a.dest / "index.npy", mmap_mode="r")
    delta = np.load(a.dest / "delta.npy", mmap_mode="r+")
    box = boxes(c)
    for record, row in enumerate(c.rows):
        done = a.dest / f"record-{record}.json"
        if record % a.shards != a.shard or done.exists():
            continue
        for k in range(1, row["blocks"], 12):
            ids = np.arange(
                row["offset"] + k, row["offset"] + min(row["blocks"], k + 12)
            )
            g = on_gpu(c.grids[ids - 1]).reshape(-1, 36, 64, 1024)
            with torch.autocast("cuda", torch.bfloat16):
                hist = (
                    dc.codec.decode_blocks(g[:, None])[0]
                    .float()
                    .clamp(0, 1)
                    .mul(255)
                    .round()
                    .byte()
                )
            src = hist.permute(0, 1, 3, 4, 2).cpu().numpy()
            crop = np.stack([crop_frames(frame, b) for frame, b in zip(src, box[ids])])
            prev = (
                torch.from_numpy(crop)
                .cuda()
                .permute(0, 1, 4, 2, 3)
                .flatten(1, 2)
                .float()
                / 255
            )
            code = on_gpu(c.codes[ids])
            with torch.autocast("cuda", torch.bfloat16):
                pred = net.decode(
                    prev, code[:, 8:].reshape(-1, 8, 15, 17).bfloat16()
                ).reshape(-1, 4, 3, 240, 272)
            residual = pred - prev[:, None, -3:]
            for j, i in enumerate(ids):
                x, y, r, b = box[i]
                side = F.interpolate(
                    residual[j].float(),
                    size=(b - y, r - x),
                    mode="bicubic",
                    align_corners=False,
                )
                side = side - code[j, 4:8, None, None, None]
                side = F.pad(side, (x % 16, (-r) % 16, y % 16, (-b) % 16))
                grid = (
                    F.conv2d(side, dc.codec.basis, stride=16)
                    .permute(2, 3, 0, 1)
                    .reshape(-1, 1024)
                )
                address = (
                    idx[i]
                    .reshape(36, 64)[y // 16 : (b + 15) // 16, x // 16 : (r + 15) // 16]
                    .flatten()
                )
                delta[address[0] : address[-1] + 1] = (
                    grid.bfloat16().view(torch.uint16).cpu().numpy()
                )
        done.write_text(json.dumps(row))
        print(record, flush=True)


class RegionalGrids:
    def __init__(self, path, dc, rows):
        if not all((path / f"record-{i}.json").exists() for i in range(len(rows))):
            raise RuntimeError("regional synthesis cache is incomplete")
        self.index = np.load(path / "index.npy", mmap_mode="r")
        self.delta = np.load(path / "delta.npy", mmap_mode="r")
        self.bias = dc.codec.basis.sum((1, 2, 3))

    def read(self, blocks, pos, code):
        return self.point_read(blocks, pos[None], code).transpose(0, 1)

    def point_read(self, blocks, pos, code):
        addr = self.index[blocks[:, None], pos]
        patch = on_gpu(self.delta[addr]).reshape(len(blocks), pos.shape[-1], 4, 256)
        outside = code[:, None, 4:8, None] * self.bias
        return (patch + outside).flatten(-2)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("allocate", "fill"))
    for key in ("root", "data", "dest"):
        p.add_argument(key, type=Path)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    a = p.parse_args()
    c = Corpus(a.data)
    if a.action == "allocate":
        allocate(c, a.dest)
    else:
        fill(a, c)


if __name__ == "__main__":
    main()
