"""Inventory IKEA ASM LACK Side Table dev3 AVI recordings and allocate disjoint splits."""

import argparse
import json
import random
import shutil
import tarfile
from pathlib import Path, PurePosixPath

import av

from shiyan_video.model import FPS, FRAMES


def partition(records, training_frames, validation_frames, seed):
    rng = random.Random(seed)
    records = list(records)
    rng.shuffle(records)
    allocations = {}
    for split, frame_budget in (("validation", validation_frames), ("train", training_frames)):
        chosen = []
        remaining = frame_budget
        while records and remaining:
            recording = records.pop()
            consumed = min(recording["frames"], remaining)
            # Keep every selected original long enough for a complete training window.
            minimum = 65 * FRAMES
            if consumed < minimum:
                extra = minimum - consumed
                donor = next((item for item in chosen if item["used_frames"] >= minimum + extra), None)
                if donor is None:
                    raise ValueError(f"cannot allocate a complete window for the last {split} recording")
                donor["used_frames"] -= extra
                consumed += extra
                remaining += extra
            chosen.append({**recording, "used_frames": consumed})
            remaining -= consumed
        if remaining:
            raise ValueError(f"{split} has {frame_budget - remaining} frames, requested {frame_budget}")
        allocations[split] = chosen
    return allocations


def prepare(archive_path, directory, train_minutes, val_minutes, seed):
    directory.mkdir(parents=True, exist_ok=True)
    records = []
    rejected = []
    with tarfile.open(archive_path, "r:") as archive:
        for member in archive:
            parts = PurePosixPath(member.name).parts
            if not member.isfile() or len(parts) < 5 or parts[-3:] != ("dev3", "images", "scan_video.avi"):
                continue
            name = parts[-4]
            if not name.replace("_", "").replace("-", "").isalnum():
                rejected.append(member.name)
                continue
            with archive.extractfile(member) as source:
                with av.open(source) as media:
                    stream = media.streams.video[0]
                    duration = (float(stream.duration * stream.time_base) if stream.duration is not None else
                                float(stream.frames / stream.average_rate))
                    frame_count = int(duration * FPS + 1e-6)
                    frame_count -= frame_count % FRAMES
                    if frame_count < 65 * FRAMES:
                        rejected.append(member.name)
                        continue
                    records.append({
                        "id": name, "file": f"videos/{name}.avi", "frames": frame_count,
                        "source_fps": float(stream.average_rate), "source_width": stream.width,
                        "source_height": stream.height, "tar_member": member.name,
                    })
        ids = {record["id"] for record in records}
        if len(ids) != len(records):
            raise ValueError("source recording IDs must be unique")
        summary = {"recordings": len(records), "valid_minutes": sum(r["frames"] for r in records) / (60 * FPS),
                   "rejected": rejected, "category": "Lack_Side_Table", "view": "dev3",
                   "fps": FPS, "split_seed": seed}
        (directory / "inventory.json").write_text(json.dumps({**summary, "sources": records}, indent=2))
        print(json.dumps(summary), flush=True)
        splits = partition(records, train_minutes * 60 * FPS, val_minutes * 60 * FPS, seed)
        (directory / "videos").mkdir(exist_ok=True)
        for split in splits.values():
            for recording in split:
                dest = directory / recording["file"]
                member = archive.getmember(recording["tar_member"])
                if not dest.exists() or dest.stat().st_size != member.size:
                    temporary = dest.with_suffix(".partial")
                    with archive.extractfile(member) as src, temporary.open("wb") as dst:
                        shutil.copyfileobj(src, dst, length=2**20)
                    temporary.replace(dest)
        manifest = {"metadata": summary, **splits}
        (directory / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps({name: {"recordings": len(items),
                             "used_minutes": sum(i["used_frames"] for i in items) / (60 * FPS)}
                      for name, items in splits.items()}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--train-minutes", type=int, default=90)
    parser.add_argument("--validation-minutes", type=int, default=15)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    if min(args.train_minutes, args.validation_minutes) < 1:
        parser.error("split durations must be positive")
    prepare(args.archive, args.directory, args.train_minutes, args.validation_minutes, args.seed)


if __name__ == "__main__":
    main()
