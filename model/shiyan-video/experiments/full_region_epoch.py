"""Train the conditional region compressor once on every later four-frame training block."""

import argparse
import json
import math
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from pretrain_visual import read_frames
from adaptive_coordinates import FEATURES, train_view
from region_codec import RegionCodec, SHAPE
from scene_regions import crop_frames, region_box
from score_sharp_packet import DisplayCodec
from train_region_codec import prep_eval, eval_pack, to_net


class Regions(Dataset):
    def __init__(self, manifest, coordinates=None):
        self.coordinates = coordinates
        rows = json.loads(manifest.read_text())["train"]
        self.segments = []
        self.blocks = 0
        for row in rows:
            n = row["used_frames"] // 4
            for start in range(1, n, 16):
                count = min(16, n - start)
                self.segments.append((manifest.parent / row["file"], start, count))
                self.blocks += count

    def __len__(self):
        return len(self.segments)

    def __getitem__(self, index):
        path, start, n = self.segments[index]
        cv2.setNumThreads(1)
        frames = read_frames(
            path, 4 * (start - 1), 4 * (n + 1), native=True, max_edge=1024
        )
        result = []
        for i in range(n):
            prev, cur = frames[4 * i : 4 * i + 4], frames[4 * i + 4 : 4 * i + 8]
            if self.coordinates:
                result.append(train_view(frames[4 * i : 4 * i + 8], self.coordinates))
                continue
            # Locate the activity on a thumbnail and train the codec on the native crop.
            # Evaluation uses the same original full-resolution selector as the earlier control.
            small = [
                cv2.resize(f, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
                for f in (prev[-1], *cur)
            ]
            x, y, r, b = region_box(small[0], small[1:])
            box = (
                4 * x,
                4 * y,
                min(4 * r, frames.shape[2]),
                min(4 * b, frames.shape[1]),
            )
            result.append(crop_frames(frames[4 * i : 4 * i + 8], box))
        return np.stack(result)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "root", "init", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("--coordinates", choices=("uniform", "mass", "wide"))
    p.add_argument("--online", action="store_true")
    p.add_argument(
        "--head-control",
        choices=("base", "local", "global"),
        help="Freeze the encoder and compare equal-budget readout refinements.",
    )
    a = p.parse_args()
    a.output.mkdir()
    torch.manual_seed(125)
    torch.set_num_threads(1)
    source = Regions(a.manifest, a.coordinates)
    if a.online:
        import swanlab

        swanlab.init(
            project="shiyan-video",
            name=f"region-{a.head_control or a.coordinates or 'baseline'}",
            mode="online",
            public=False,
            on_online_error="raise",
            config={
                "later_blocks": source.blocks,
                "coordinate_mode": a.coordinates,
                "init": a.init.name,
                "block_values": 2048,
            },
        )
    loader = DataLoader(
        source,
        batch_size=None,
        shuffle=True,
        generator=torch.Generator().manual_seed(125) if a.head_control else None,
        num_workers=a.workers,
        prefetch_factor=1,
        multiprocessing_context="spawn",
    )
    net = RegionCodec().cuda().to(memory_format=torch.channels_last)
    net.load_state_dict(torch.load(a.init, weights_only=True))
    if a.head_control:
        from head_context_control import configure

        configure(net, a.head_control)
    trainable = sum(p.numel() for p in net.parameters() if p.requires_grad)
    print(json.dumps({"trainable_parameters": trainable}), flush=True)
    opt = torch.optim.AdamW(
        [p for p in net.parameters() if p.requires_grad], lr=0.00015, fused=True
    )
    seen = step = 0
    start = time.monotonic()
    for segment in loader:
        for batch in segment.split(8):
            x = to_net(batch)
            prev, cur = x[:, :12], x[:, 12:]
            with torch.autocast("cuda", torch.bfloat16):
                if a.coordinates:
                    code = (
                        net.encoder(prev, cur)
                        .flatten(1)[:, :FEATURES]
                        .bfloat16()
                        .float()
                    )
                    z = torch.nn.functional.pad(code, (0, 2040 - FEATURES)).reshape(
                        -1, 8, 15, 17
                    )
                    pred = net.decode(prev, z)
                else:
                    pred, _ = net(prev, cur)
            truth = cur.reshape(len(x), 4, 3, *SHAPE)
            err = (pred.float().reshape_as(truth) - truth).square().mean(2)
            mask = truth.mean(2).diff(dim=1).abs() >= 5 / 255
            loss = err.mean() + 0.65 * (err[:, 1:] * mask).sum() / mask.sum().clamp_min(
                1
            )
            seen += len(batch)
            step += 1
            lr = (
                0.00015
                * min(1, step / 45)
                * (0.15 + 0.425 * (1 + math.cos(math.pi * seen / source.blocks)))
            )
            opt.param_groups[0]["lr"] = lr
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1)
            opt.step()
            if step % 64 == 0:
                if a.online:
                    swanlab.log(
                        {
                            "train/loss": loss.item(),
                            "train/lr": lr,
                            "train/epoch": seen / source.blocks,
                        },
                        step=step,
                    )
                print(
                    json.dumps(
                        dict(
                            step=step,
                            blocks=seen,
                            epoch=seen / source.blocks,
                            loss=loss.item(),
                            lr=lr,
                            seconds=time.monotonic() - start,
                        )
                    ),
                    flush=True,
                )
    if seen != source.blocks:
        raise RuntimeError(f"trained {seen} of {source.blocks} blocks")
    torch.save(net.state_dict(), a.output / "weights.pt")
    dc = DisplayCodec(a.root.parent / "cache/decoder.pt", "cuda")
    scores = {}
    with torch.inference_mode():
        net.eval()
        for cache, indices, split in [
            (a.root.parent / "cache", range(3), "train"),
            (a.root / "eval-cache", range(3, 7), "dev"),
        ]:
            for i in indices:
                key = f"{split}-{i}"
                if a.coordinates:
                    from measure_coordinates import measure

                    scores[key] = measure(
                        net, dc, cache, i, a.coordinates, a.output, split
                    )
                    continue
                scores[key] = eval_pack(
                    net, prep_eval(cache, i, dc), dc, a.output / f"{key}.npz"
                )
    (a.output / "scores.json").write_text(
        json.dumps(
            dict(blocks=seen, steps=step, trainable_parameters=trainable, scores=scores)
        )
    )
    if a.online:
        swanlab.log(
            {f"{k}/{m}": val for k, row in scores.items() for m, val in row.items()},
            step=step,
        )
        swanlab.finish()
    print(json.dumps(scores), flush=True)


if __name__ == "__main__":
    main()
