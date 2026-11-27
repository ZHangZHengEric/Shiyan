"""Download and verify the pinned main and supplementary corpus manifests."""

import argparse
import csv
import fcntl
import hashlib
import json
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


def sources(manifests):
    entries = {}
    for manifest in manifests:
        with manifest.open(encoding="utf-8") as stream:
            for row in csv.DictReader(stream, delimiter="\t"):
                if "local_path" in row:
                    row = {
                        **row, "path": row["local_path"], "digest": row["sha256"], "algorithm": "sha256",
                        "url": f"https://huggingface.co/datasets/{row['repository']}/resolve/"
                               f"{row['revision']}/{row['source_path']}",
                    }
                path = Path(row["path"])
                if path.is_absolute() or ".." in path.parts:
                    raise ValueError(f"Invalid local path: {path}")
                if row["path"] in entries and row["digest"] != entries[row["path"]]["digest"]:
                    raise ValueError(f"Conflicting checksums: {path}")
                entries[row["path"]] = row
    return sorted(entries.values(), key=lambda row: int(row["bytes"]))


def verify(path, row):
    digest = hashlib.new(row["algorithm"])
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024**2), b""):
            digest.update(chunk)
    if path.stat().st_size != int(row["bytes"]) or digest.hexdigest() != row["digest"]:
        raise ValueError(f"Checksum or size mismatch: {path}")


def download(root, row):
    path = root / row["path"]
    if path.is_file():
        verify(path, row)
        return row
    path.parent.mkdir(parents=True, exist_ok=True)
    staged = path.with_suffix(path.suffix + ".part")
    stalled = 0
    while stalled < 12:
        previous = staged.stat().st_size if staged.exists() else 0
        if previous == int(row["bytes"]):
            verify(staged, row)
            staged.replace(path)
            return row
        if previous > int(row["bytes"]):
            raise ValueError(f"Unexpected partial size: {staged}")
        result = subprocess.run([
            "curl", "--fail", "--location", "--silent", "--show-error", "--http1.1",
            "--connect-timeout", "12", "--speed-time", "45", "--speed-limit", "8192",
            "--continue-at", "-", "--output", str(staged), row["url"],
        ], check=False)
        size = staged.stat().st_size if staged.exists() else 0
        if result.returncode == 33 and size:
            raise ValueError(f"Server declined resume of {staged}")
        stalled = 0 if size > previous else stalled + 1
        if stalled:
            time.sleep(min(30, 2**stalled))
    raise RuntimeError(f"No download progress: {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", action="append", type=Path, required=True)
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    rows = sources(args.manifest)
    args.receipt.parent.mkdir(parents=True, exist_ok=True)
    complete, failed = [], []
    with args.receipt.with_suffix(".lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(download, args.raw_dir, row): row for row in rows}
            for future in as_completed(futures):
                try:
                    row = future.result()
                except Exception as error:
                    failed.append(futures[future]["path"])
                    print("FAILED", failed[-1], error, flush=True)
                    continue
                complete.append(row)
                staged = args.receipt.with_suffix(".tmp")
                staged.write_text(json.dumps(complete, indent=2) + "\n")
                staged.replace(args.receipt)
                print("VERIFIED", row["path"], row["bytes"], flush=True)
    if failed:
        raise SystemExit(f"{len(failed)} shards failed")


if __name__ == "__main__":
    main()
