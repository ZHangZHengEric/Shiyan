"""Download textured ABO meshes and prepare a reproducible asset-disjoint split."""

import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import csv
import gzip
from itertools import islice, zip_longest
import json
from pathlib import Path
import random
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory
from urllib.request import Request, urlopen

import numpy as np

from shiyan.three_d.assets import pack_glb
from shiyan.three_d.data import atomic_write, file_digest

BASE = "https://amazon-berkeley-objects.s3.amazonaws.com/3dmodels/original/"
MAX_BYTES = 24 * 1024 * 1024


def candidates(path, seed):
    with gzip.open(path, "rt", newline="") as stream:
        rows = []
        reserve = []
        for row in csv.DictReader(stream):
            extents = [float(row[f"extent_{axis}"]) for axis in "xyz"]
            faces = int(row["faces"])
            if (
                row["path"].endswith(".glb")
                and 450 <= faces <= 95000
                and int(row["textures"]) >= 1
                and max(extents) > 0
                and min(extents) / max(extents) >= 0.05
                and max(int(row["image_height_max"]), int(row["image_width_max"]))
                <= 4096
            ):
                if (
                    800 <= faces <= 35000
                    and int(row["textures"]) >= 2
                    and min(extents) / max(extents) >= 0.10
                ):
                    rows.append(row)
                else:
                    reserve.append(row)
    shuffle = random.Random(seed)
    groups = [
        [row for row in rows if low <= int(row["faces"]) < high]
        for low, high in ((800, 3500), (3500, 10000), (10000, 35001))
    ]
    for group in groups:
        shuffle.shuffle(group)
    ordered = [row for group in zip(*groups) for row in group]
    balanced = len(ordered) // len(groups)
    remaining = [row for group in groups for row in group[balanced:]]
    shuffle.shuffle(remaining)
    shuffle.shuffle(reserve)
    return ordered + remaining + reserve


def fetch_range(url, start, stop):
    request = Request(url, headers={"Range": f"bytes={start}-{stop - 1}"})
    with urlopen(request, timeout=20) as response:
        if response.status != 206:
            return None
        return response.read(stop - start)


def geometry_probe(url):
    """Fetch a GLB's triangle data without transferring its texture images."""
    prefix = fetch_range(url, 0, 65536)
    if prefix is None:
        return None
    magic, version, total, json_size, json_kind = struct.unpack("<4sIII4s", prefix[:20])
    if magic != b"glTF" or version != 2 or json_kind != b"JSON":
        raise ValueError("expected GLB 2.0 JSON header")
    if total > MAX_BYTES:
        raise ValueError("source exceeds size cap")
    if total == len(prefix):
        return prefix
    binary_offset = 28 + json_size
    if binary_offset > len(prefix):
        prefix = fetch_range(url, 0, binary_offset)
        if prefix is None:
            return None
    binary_size, binary_kind = struct.unpack(
        "<I4s", prefix[binary_offset - 8 : binary_offset]
    )
    if binary_kind != b"BIN\0":
        return None
    document = json.loads(prefix[20 : 20 + json_size])
    views = document["bufferViews"]
    geometry = {a["bufferView"] for a in document["accessors"] if "bufferView" in a}
    if not geometry or len(document["buffers"]) != 1:
        return None
    first = min(views[i].get("byteOffset", 0) for i in geometry)
    last = max(views[i].get("byteOffset", 0) + views[i]["byteLength"] for i in geometry)
    if last > binary_size or binary_offset + last > total or last <= first:
        raise ValueError("invalid GLB geometry range")
    if binary_offset + last <= len(prefix):
        binary = prefix[binary_offset + first : binary_offset + last]
    else:
        binary = fetch_range(url, binary_offset + first, binary_offset + last)
        if binary is None or len(binary) != last - first:
            return None
    for index, view in enumerate(views):
        if index in geometry:
            view["byteOffset"] = view.get("byteOffset", 0) - first
        else:
            views[index] = {"buffer": 0, "byteOffset": 0, "byteLength": 1}
    document["buffers"][0]["byteLength"] = len(binary)
    for key in ("images", "textures", "samplers"):
        document.pop(key, None)
    document["materials"] = [{} for _ in document.get("materials", [])]
    return pack_glb(document, binary)


def inspect_mesh(path):
    result = subprocess.run(
        [sys.executable, str(Path(__file__).with_name("validate_mesh.py")), str(path)],
        capture_output=True,
        text=True,
        timeout=50,
        check=True,
    )
    inspected = json.loads(result.stdout)
    if "error" in inspected:
        raise ValueError(inspected["error"])
    return inspected


def download_glb(url, path):
    with TemporaryDirectory(prefix="shiyan-download-") as temp:
        temporary = Path(temp) / "source.glb"
        subprocess.run(
            [
                "curl",
                "--fail",
                "--location",
                "--silent",
                "--show-error",
                "--connect-timeout",
                "10",
                "--max-time",
                "55",
                "--max-filesize",
                str(MAX_BYTES),
                "--output",
                str(temporary),
                url,
            ],
            capture_output=True,
            timeout=60,
            check=True,
        )
        contents = temporary.read_bytes()
        if contents[:4] != b"glTF" or len(contents) > MAX_BYTES:
            raise ValueError("invalid or oversized GLB")
        atomic_write(path, contents)


def download_and_validate(job):
    row, directory = job
    name = row["3dmodel_id"]
    url = row["url"] if "url" in row else BASE + row["path"]
    path = directory / f"{name}.glb"
    try:
        if not path.is_file():
            probe = None if "url" in row else geometry_probe(url)
            if probe is not None:
                with TemporaryDirectory(prefix="shiyan-abo-") as temp:
                    preview = Path(temp) / "geometry.glb"
                    preview.write_bytes(probe)
                    inspect_mesh(preview)
            download_glb(url, path)
        inspected = inspect_mesh(path)
        if not inspected["has_base_texture"]:
            raise ValueError("mesh has no base color texture")
        occupancy = np.unpackbits(
            np.frombuffer(bytes.fromhex(inspected["fingerprint"]), dtype=np.uint8),
            count=14**3,
        )
        return (
            {
                "id": name,
                "glb": str(path.resolve()),
                "url": url,
                "group": inspected["group"],
                "faces": inspected["faces"],
                "textures": int(row["textures"]),
                "license": row.get("license", "CC BY 4.0"),
                "attribution": row.get("attribution", "Amazon.com"),
                "source_group": row.get("source_group", name),
            },
            occupancy.astype(np.float32),
            None,
        )
    except (
        OSError,
        ValueError,
        KeyError,
        IndexError,
        RuntimeError,
        AssertionError,
        struct.error,
        subprocess.SubprocessError,
    ) as error:
        return None, None, {"id": name, "reason": str(error)}


def load_extension(directory, target, dev):
    manifest = directory / "source.jsonl"
    rows = [json.loads(line) for line in manifest.read_text().splitlines()]
    for row in rows:
        row["glb"] = str((directory / row["glb"]).resolve())
    by_id = {row["id"]: row for row in rows}
    preserved = {row["id"] for row in rows if row["split"] == "val"}
    if len(by_id) != len(rows) or len(preserved) != dev or len(rows) >= target:
        raise ValueError(
            "extension must retain the previous dev set and add train assets"
        )
    with np.load(directory / "acquisition-state.npz", allow_pickle=False) as state:
        entries = json.loads(state["accepted"].item())
        rejected = json.loads(state["rejected"].item())
        fingerprints = state["fingerprints"]
    if (
        fingerprints.shape != (len(rows), 14**3)
        or len(entries) != len(rows)
        or {row["id"] for row in entries} != set(by_id)
        or any(row["group"] != by_id[row["id"]]["group"] for row in entries)
        or any(not Path(row["glb"]).is_file() for row in rows)
    ):
        raise ValueError("existing assets do not match the saved acquisition state")
    return (
        [{**row, **by_id[row["id"]]} for row in entries],
        rejected,
        fingerprints,
        preserved,
        file_digest(manifest),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--source-size-index", type=Path)
    parser.add_argument("--additional-source", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--train", type=int, default=500)
    parser.add_argument("--dev", type=int, default=50)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--seed", type=int, default=1203)
    parser.add_argument("--extend-from", type=Path)
    parser.add_argument("--minimum-new-faces", type=int, default=0)
    parser.add_argument("--maximum-new-overlap", type=float, default=0.94)
    args = parser.parse_args()
    if min(args.train, args.dev, args.workers) < 1:
        parser.error("train, dev and workers must be positive")
    if args.extend_from and args.extend_from.resolve() == args.output.resolve():
        parser.error("use a separate output directory to extend an existing split")
    if args.minimum_new_faces < 0 or not 0 < args.maximum_new_overlap <= 0.94:
        parser.error(
            "face minimum must be nonnegative and maximum training overlap must be within (0, 0.94]"
        )
    directory = args.output / "raw"
    directory.mkdir(parents=True, exist_ok=True)
    ids = candidates(args.metadata, args.seed)
    if args.source_size_index:
        with args.source_size_index.open() as stream:
            sizes = {
                row["id"]: int(row["source_bytes"])
                for row in map(json.loads, stream)
                if row.get("source_bytes")
            }
        ids = [row for row in ids if sizes.get(row["3dmodel_id"], 0) <= MAX_BYTES]
    if args.additional_source:
        with args.additional_source.open() as stream:
            additional = [json.loads(line) for line in stream]
        random.Random(args.seed).shuffle(additional)
        ids = [
            row
            for pair in zip_longest(additional, ids)
            for row in pair
            if row is not None
        ]
    total = args.train + args.dev
    fingerprints = np.empty((total, 14**3), dtype=np.float32)
    occupied = np.empty(total, dtype=np.float32)
    accepted, rejected, signatures = [], [], set()
    previous_dev = None
    extension_digest = ""
    if args.extend_from:
        accepted, rejected, initial, previous_dev, extension_digest = load_extension(
            args.extend_from, total, args.dev
        )
        fingerprints[: len(accepted)] = initial
    state_path = args.output / "acquisition-state.npz"
    if state_path.exists():
        with np.load(state_path, allow_pickle=False) as state:
            accepted = json.loads(state["accepted"].item())
            rejected = json.loads(state["rejected"].item())
            saved_extension = (
                state["extension_digest"].item() if "extension_digest" in state else ""
            )
            if (
                state["target"].item() != total
                or state["seed"].item() != args.seed
                or saved_extension != extension_digest
                or state.get("minimum_new_faces", np.array(0)).item()
                != args.minimum_new_faces
                or state.get("maximum_new_overlap", np.array(0.94)).item()
                != args.maximum_new_overlap
            ):
                raise ValueError(
                    "resume requires the same acquisition count, seed, base split and diversity limits"
                )
            fingerprints[: len(accepted)] = state["fingerprints"]
    occupied[: len(accepted)] = fingerprints[: len(accepted)].sum(axis=1)
    training_slots = np.ones(total, dtype=bool)
    training_slots[: len(accepted)] = [row.get("split") != "val" for row in accepted]
    signatures = {row["group"] for row in accepted}
    # A terminated one-file validator gives no answer about mesh quality.
    rejected = [row for row in rejected if not row["reason"].startswith("Command ")]
    processed = {row["id"] for row in accepted} | {row["id"] for row in rejected}
    ids = [
        row
        for row in ids
        if row["3dmodel_id"] not in processed
        and (not row.get("faces") or int(row["faces"]) >= args.minimum_new_faces)
    ]
    downloaded = {path.stem for path in directory.glob("*.glb")}
    ids.sort(key=lambda row: row["3dmodel_id"] not in downloaded)
    source_groups = {row.get("source_group", row["id"]) for row in accepted}
    print(json.dumps({"metadata_candidates": len(ids), "target": total}), flush=True)
    jobs = iter((row, directory) for row in ids)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        pending = {
            pool.submit(download_and_validate, job)
            for job in islice(jobs, 2 * args.workers if len(accepted) < total else 0)
        }
        since_checkpoint = 0
        while pending and len(accepted) < total:
            done, pending = wait(pending, return_when=FIRST_COMPLETED)
            for future in done:
                entry, fingerprint, error = future.result()
                job = next(jobs, None)
                if job is not None:
                    pending.add(pool.submit(download_and_validate, job))
                since_checkpoint += 1
                if error:
                    rejected.append(error)
                    continue
                if entry["faces"] < args.minimum_new_faces:
                    rejected.append(
                        {
                            "id": entry["id"],
                            "reason": "fewer faces than required for the new assets",
                        }
                    )
                    continue
                count = len(accepted)
                inner = fingerprints[:count] @ fingerprint
                overlap = inner / np.maximum(
                    1, occupied[:count] + fingerprint.sum() - inner
                )
                if (
                    entry["source_group"] in source_groups
                    or entry["group"] in signatures
                    or (overlap > 0.94).any()
                ):
                    rejected.append(
                        {
                            "id": entry["id"],
                            "reason": "near-identical normalized geometry",
                        }
                    )
                    continue
                if (overlap[training_slots[:count]] > args.maximum_new_overlap).any():
                    rejected.append(
                        {
                            "id": entry["id"],
                            "reason": "above the new training overlap cap",
                        }
                    )
                    continue
                if fingerprint.sum() < 8:
                    rejected.append(
                        {
                            "id": entry["id"],
                            "reason": "negligible closed volume on probe grid",
                        }
                    )
                    continue
                accepted.append(entry)
                signatures.add(entry["group"])
                source_groups.add(entry["source_group"])
                fingerprints[count] = fingerprint
                occupied[count] = fingerprint.sum()
                if len(accepted) == total:
                    break
            if (
                since_checkpoint < max(1, args.workers // 2)
                and pending
                and len(accepted) < total
            ):
                continue
            since_checkpoint = 0
            print(
                json.dumps({"accepted": len(accepted), "rejected": len(rejected)}),
                flush=True,
            )
            temporary = state_path.with_suffix(".tmp")
            with temporary.open("wb") as stream:
                np.savez_compressed(
                    stream,
                    seed=args.seed,
                    target=total,
                    accepted=json.dumps(accepted),
                    rejected=json.dumps(rejected),
                    fingerprints=fingerprints[: len(accepted)].astype(bool),
                    extension_digest=extension_digest,
                    minimum_new_faces=args.minimum_new_faces,
                    maximum_new_overlap=args.maximum_new_overlap,
                )
            temporary.replace(state_path)
        for future in pending:
            future.cancel()
    atomic_write(
        args.output / "rejected.json", (json.dumps(rejected, indent=2) + "\n").encode()
    )
    if len(accepted) < total:
        raise RuntimeError(f"only {len(accepted)} distinct usable meshes")
    rng = random.Random(args.seed + 1)
    accepted.sort(key=lambda row: row["faces"])
    if previous_dev is None:
        previous_dev = {
            accepted[int(rng.choice(bucket))]["id"]
            for bucket in np.array_split(np.arange(total), args.dev)
        }
    for row in accepted:
        row["split"] = "val" if row["id"] in previous_dev else "train"
    atomic_write(
        args.output / "source.jsonl",
        "".join(json.dumps(row) + "\n" for row in accepted).encode(),
    )
    print(json.dumps({"train": args.train, "dev": args.dev}), flush=True)


if __name__ == "__main__":
    main()
