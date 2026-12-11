"""Stage native frozen codec grids once in temporary RAM for train-set fitting experiments."""

import argparse
import json
from pathlib import Path
import shutil

import cv2
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from pretrain_visual import read_frames
from region_codec import RegionCodec
from scene_regions import crop_frames
from score_sharp_packet import DisplayCodec
from train_region_codec import to_net


class Segments(Dataset):
    def __init__(self, manifest, rows, shard, shards, dest):
        self.root = manifest.parent
        self.items = []
        for i, row in enumerate(rows):
            if i % shards != shard or (dest / f"record-{i}.json").exists():
                continue
            count = row["blocks"]
            for start in range(0, count, 16):
                self.items.append((i, row["file"], start, min(16, count - start)))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        cv2.setNumThreads(1)
        record, filename, start, n = self.items[idx]
        first = max(0, start - 1)
        frames = read_frames(
            self.root / filename,
            first * 4,
            (n + start - first) * 4,
            native=True,
            max_edge=1024,
        )
        return record, start, frames


def allocate(manifest, dest):
    rows = json.loads(manifest.read_text())["train"]
    offset = 0
    records = []
    for row in rows:
        blocks = row["used_frames"] // 4
        records.append(dict(file=row["file"], blocks=blocks, offset=offset))
        offset += blocks
    size = offset * (36 * 64 * 1024 * 2 + 2048 * 2 + 36 * 64 * 2)
    if shutil.disk_usage(dest.parent).free < size + 2**30:
        raise RuntimeError("insufficient temporary RAM filesystem space")
    dest.mkdir(exist_ok=False)
    for name, shape, dtype in [
        ("grids", (offset, 36 * 64, 1024), np.uint16),
        ("codes", (offset, 2048), np.uint16),
        ("mass", (offset, 36 * 64), np.float16),
    ]:
        np.lib.format.open_memmap(
            dest / f"{name}.npy", mode="w+", dtype=dtype, shape=shape
        )
    (dest / "sources.json").write_text(json.dumps(records))
    print(
        "frames",
        4 * offset,
        "later blocks",
        offset - len(rows),
        "bytes",
        size,
        flush=True,
    )


def boxes_from_mass(act, width, height):
    result = []
    for image in act:
        mass = image * (image > max(2.0, np.quantile(image, 0.99) * 0.028))
        if mass.sum() < 3:
            result.append((0, 0, width, height))
            continue

        def span(axis, upper):
            c = np.cumsum(mass.sum(axis), dtype=np.float64)
            left, right = np.searchsorted(c, [0.006 * c[-1], 0.994 * c[-1]])
            return max(0, (int(left) - 2) * 8), min(upper, (int(right) + 3) * 8)

        x, r = span(0, width)
        y, b = span(1, height)
        result.append((x, y, r, b))
    return result


@torch.no_grad()
def packets(model, hist, cur):
    # Canonical region_box uses the area mean over nonoverlapping 8x8 pixels.
    n, _, height, width, _ = cur.shape
    diff = (cur.float() - hist[:, -1:].float()).abs().mean(-1).amax(1)
    act = F.avg_pool2d((diff - 4).clamp_min(0).pow(1.5)[:, None], 8)[:, 0]
    boxes = boxes_from_mass(act.cpu().numpy(), width, height)
    history = hist.cpu().numpy()
    source = cur.cpu().numpy()
    crops = np.stack(
        [
            crop_frames(np.concatenate((history[i], source[i])), box)
            for i, box in enumerate(boxes)
        ]
    )
    x = to_net(crops)
    with torch.autocast("cuda", torch.bfloat16):
        feature = model.encoder(x[:, :12], x[:, 12:]).flatten(1)
    intensity = (cur.float() - hist[:, -1:].float()).mean(-1)
    outside = []
    for i, (x0, y, r, b) in enumerate(boxes):
        total = intensity[i].sum((1, 2)) - intensity[i, :, y:b, x0:r].sum((1, 2))
        outside.append(total / max(1, height * width - (r - x0) * (b - y)) / 255)
    code = torch.cat(
        (feature.new_tensor(boxes) / 8, torch.stack(outside), feature), 1
    ).bfloat16()
    assert code.shape == (n, 2048)
    return code


@torch.inference_mode()
def fill(args):
    rows = json.loads((args.dest / "sources.json").read_text())
    ds = Segments(args.manifest, rows, args.shard, args.shards, args.dest)
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    loader = DataLoader(
        ds,
        batch_size=None,
        num_workers=args.workers,
        multiprocessing_context="spawn",
        prefetch_factor=1,
    )
    dc = DisplayCodec(args.root.parent / "cache/decoder.pt", "cuda")
    en = RegionCodec().cuda().eval()
    en.load_state_dict(
        torch.load(args.root / "full-region-epoch/weights.pt", weights_only=True)
    )
    arrays = {
        k: np.load(args.dest / (k + ".npy"), mmap_mode="r+")
        for k in ("codes", "mass", "grids")
    }
    for record, start, frames in loader:
        row = rows[record]
        first = int(start > 0)
        rgb = frames.cuda().unflatten(0, (-1, 4))
        assert rgb.shape[2:] == (576, 1024, 3)
        x = rgb.permute(0, 1, 4, 2, 3).float() / 255
        with torch.autocast("cuda", torch.bfloat16):
            grid = dc.codec.encode_blocks(x)[0][:, 0].contiguous().bfloat16()
            prev_rgb = dc.codec.decode_blocks(grid[:-1, None])[0].clamp(0, 1)
        # DisplayCodec's normal history path casts the decoded RGB to float before rounding.
        prev = (
            prev_rgb.float().mul(255).round().byte().permute(0, 1, 3, 4, 2).contiguous()
        )
        code = packets(en, prev, rgb[1:])
        idx = row["offset"] + start
        n = len(grid) - first
        arrays["grids"][idx : idx + n] = (
            grid[first:].reshape(n, 36 * 64, 1024).view(torch.uint16).cpu().numpy()
        )
        mass = F.avg_pool2d(x[first:].mean(2).diff(dim=1).abs().mean(1)[:, None], 16)
        arrays["mass"][idx : idx + n] = mass.flatten(1).half().cpu().numpy()
        begin = idx + 1 - first
        arrays["codes"][begin : idx + n] = code.view(torch.uint16).cpu().numpy()
        if start + n == row["blocks"]:
            (args.dest / f"record-{record}.json").write_text(json.dumps(row))
            print(record, row["blocks"], flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("allocate", "fill"))
    for name in ("manifest", "root", "dest"):
        p.add_argument(name, type=Path)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()
    if args.action == "allocate":
        allocate(args.manifest, args.dest)
    else:
        fill(args)


if __name__ == "__main__":
    main()
