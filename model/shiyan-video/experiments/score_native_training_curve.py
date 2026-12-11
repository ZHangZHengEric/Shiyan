"""Pool training PSNR and measure the learned change to the input hand crops at each checkpoint."""

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np


def changes(folder, panels):
    signal, update, close, total = 0.0, 0.0, 0, 0
    for i in range(panels):
        with np.load(folder / f"clip-{i}.npz") as sample:
            target, initial, frames = (
                sample[k].astype(np.float32) for k in ("original", "initial", "frames")
            )
        moved = np.abs(np.diff(target.mean(-1), axis=0)) >= 5
        moved[3::4] = False  # between four-frame blocks
        delta = (frames[1:] - initial[1:])[moved]
        desired = (target[1:] - initial[1:])[moved]
        signal += np.square(desired).sum(dtype="d")
        update += np.square(delta).sum(dtype="d")
        close += int((np.abs(delta) <= 1).sum())
        total += delta.size
    return [math.sqrt(v / total) for v in (signal, update)] + [close / total]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("runs", nargs="+", type=Path)
    args = parser.parse_args()
    with args.output.open("w", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow(
            [
                "run",
                "optimizer_step",
                "scene_eval_blocks",
                "hand_db",
                "base_hand_db",
                "codec_hand_db",
                "scene_motion_db",
                "scene_full_db",
                "base_error_hand_rms_u8",
                "model_change_hand_rms_u8",
                "hand_channels_within_one_gray_fraction",
            ]
        )
        for run in args.runs:
            folders = sorted(
                run.glob("step-*/scores.json"),
                key=lambda p: int(p.parent.name.split("-")[1]),
            )
            for scores in folders:
                folder = scores.parent
                row = json.loads(scores.read_text())
                scene, hand = row["scene"], row["hand_db"]
                values = [
                    hand["frames"],
                    hand["initial"],
                    hand["codec"],
                    10
                    * math.log10(scene["motion_pixels"] / scene["frames_motion_sse"]),
                    10 * math.log10(scene["pixels"] / scene["frames_sse"]),
                    *changes(folder, len(row["panel"])),
                ]
                writer.writerow(
                    [
                        run.name,
                        folder.name.split("-")[1],
                        row["blocks"],
                        *(round(x, 6) for x in values),
                    ]
                )


if __name__ == "__main__":
    main()
