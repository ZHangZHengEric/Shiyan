"""Temporary, lossless local-region pilot samples drawn from disjoint original recordings."""

import argparse
import json
from pathlib import Path
import numpy as np
import cv2
import torch
from pretrain_visual import read_frames
from scene_regions import region_box, crop_frames, detail_region


def main():
    p = argparse.ArgumentParser()
    for k in ("manifest", "panels", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    a = p.parse_args()
    m = json.loads(a.manifest.read_text())
    panels = json.loads(a.panels.read_text())
    excluded = {s["file"] for s in panels}
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    a.out.mkdir(exist_ok=True)
    trains = [r for r in m["train"] if Path(r["file"]).name not in excluded]
    for i, row in enumerate(trains):
        if i % a.shards != a.shard:
            continue
        usable = row["used_frames"]
        starts = sorted(
            set(int(v) // 4 * 4 for v in np.linspace(4, max(4, usable - 40), 10))
        )
        dest = a.out / f"training-{i:03d}"
        dest.mkdir(exist_ok=True)
        count = 0
        for start in starts:
            frames = read_frames(
                a.manifest.parent / row["file"], start, 36, native=True, max_edge=1024
            )
            for t in range(4, len(frames), 4):
                hist, cur = frames[t - 4 : t], frames[t : t + 4]
                box = region_box(hist[-1], cur)
                data = crop_frames(np.concatenate((hist, cur)), box)
                # PNG retains the decoded source precision and bounds temporary storage.
                if not cv2.imwrite(
                    str(dest / f"{count:03d}.png"),
                    data.reshape(8 * data.shape[1], data.shape[2], 3),
                    [cv2.IMWRITE_PNG_COMPRESSION, 1],
                ):
                    raise OSError(dest)
                count += 1
        (dest / "source.json").write_text(
            json.dumps(dict(source=row["file"], starts=starts, blocks=count))
        )
        print(i, count, flush=True)
    if a.shard == 0:
        specs = []
        for split, records in [
            ("held-train", trains[:: max(1, len(trains) // 3)][:3]),
            ("dev", m["validation"][:: max(1, len(m["validation"]) // 4)][:4]),
        ]:
            for j, row in enumerate(records):
                start = int(row["used_frames"] * 0.48) // 4 * 4
                fs = read_frames(
                    a.manifest.parent / row["file"],
                    start,
                    72,
                    native=True,
                    max_edge=1024,
                )
                specs.append(
                    dict(
                        file=Path(row["file"]).name,
                        first_frame=start,
                        relative_box=detail_region(fs),
                        split=split,
                    )
                )
        (a.out / "evaluation.json").write_text(json.dumps(specs))


if __name__ == "__main__":
    main()
