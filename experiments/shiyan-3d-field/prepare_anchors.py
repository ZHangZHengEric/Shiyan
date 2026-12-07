"""Build one set of spatial probes labeled by each prepared source mesh."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from hashlib import sha256
from inspect import getfile
from io import BytesIO
import json
from pathlib import Path

import numpy as np

from diagnose_silhouettes import camera_basis, silhouette
from shiyan.three_d.assets import CONTAINMENT_METHOD, Asset
from shiyan.three_d.data import atomic_write, file_digest


def view_rays(rgb, dimensions, camera, rng):
    mask = silhouette(rgb, dimensions)
    height, width = mask.shape
    source_width, source_height = dimensions
    y, x = np.indices(mask.shape)
    u = ((x.ravel() + 0.5) / width - 0.5) * source_width
    v = (0.5 - (y.ravel() + 0.5) / height) * source_height
    origin, forward, right, up = camera_basis(camera)
    pitch = 0.9 / min(dimensions)
    directions = forward + pitch * (u[:, None] * right + v[:, None] * up)
    denominator = np.where(np.abs(directions) < 1e-8, 1e-8, directions)
    low = (-0.82 - origin) / denominator
    high = (0.82 - origin) / denominator
    near = np.maximum(np.minimum(low, high).max(axis=1), 0)
    far = np.maximum(low, high).min(axis=1)
    valid = np.flatnonzero(near < far)
    if not len(valid):
        raise ValueError("no visible rays intersect the normalized asset volume")
    mask = mask.ravel()
    foreground = valid[mask[valid]]
    background = valid[~mask[valid]]
    chosen = np.concatenate(
        [
            rng.choice(pool if len(pool) else valid, 48, replace=len(pool) < 48)
            for pool in (foreground, background)
        ]
    )
    t = np.linspace(near[chosen], far[chosen], 48, axis=1)
    return (
        (origin + t[..., None] * directions[chosen, None, :]).astype(np.float16),
        mask[chosen],
    )


def label_occupancy(source, points):
    asset = Asset(source)
    result = np.empty(len(points), dtype=bool)
    for start in range(0, len(points), 65536):
        end = start + 65536
        result[start:end] = asset.contains(points[start:end])
    return result


def occupancy_cache_folder(folder, points):
    if folder is None:
        return None
    sampling = sha256(points.tobytes()).hexdigest()
    implementation = file_digest(Path(getfile(Asset)))
    target = folder / CONTAINMENT_METHOD / implementation / sampling
    target.mkdir(parents=True, exist_ok=True)
    return target


def cached_occupancy(source, points, digest, folder):
    if folder is None:
        return label_occupancy(source, points)
    path = folder / f"{digest}.npy"
    if path.is_file():
        cached = np.load(path, allow_pickle=False)
        if cached.shape != ((len(points) + 7) // 8,) or cached.dtype != np.uint8:
            raise ValueError(f"invalid cached occupancy in {path}")
        return np.unpackbits(cached, count=len(points)).astype(bool)
    labels = label_occupancy(source, points)
    with BytesIO() as buffer:
        np.save(buffer, np.packbits(labels), allow_pickle=False)
        atomic_write(path, buffer.getvalue())
    return labels


def init_occupancy_worker(points, folder=None):
    global worker_points, worker_cache
    worker_points = points
    worker_cache = folder


def label_worker(job):
    source, digest = job
    return cached_occupancy(source, worker_points, digest, worker_cache)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--points", type=int, default=8192)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--rays", action="store_true")
    parser.add_argument("--grid-size", type=int)
    parser.add_argument("--uniform-only", action="store_true")
    parser.add_argument("--train-only", action="store_true")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--occupancy-cache", type=Path)
    args = parser.parse_args()
    if args.points < 2:
        parser.error("--points must be at least 2")
    if args.seed < 0:
        parser.error("--seed must be nonnegative")
    if args.grid_size is not None and args.grid_size < 2:
        parser.error("--grid-size must be at least 2")
    if args.uniform_only and args.grid_size is not None:
        parser.error("select either uniform random probes or a fixed lattice")
    if args.workers < 0:
        parser.error("--workers cannot be negative")

    manifest_path = args.dataset / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    sources = {
        row["digest"]: Path(row["path"])
        for row in json.loads((args.dataset / "preparation.json").read_text())[
            "sources"
        ]
    }
    rows = manifest["assets"]
    train = [row for row in rows if row["split"] == "train"]
    if not train:
        raise ValueError("geometry probes require a nonempty training split")
    if args.train_only:
        rows = train
    rng = np.random.default_rng(args.seed)
    if args.grid_size:
        axis = np.linspace(-1, 1, args.grid_size, dtype=np.float32)
        points = np.stack(
            np.meshgrid(axis, axis, axis, indexing="ij"), axis=-1
        ).reshape(-1, 3)
    elif args.uniform_only:
        points = rng.uniform(-1, 1, (args.points, 3)).astype(np.float32)
    else:
        uniform = args.points // 2
        near_counts = np.bincount(
            rng.permutation(np.resize(np.arange(len(train)), args.points - uniform)),
            minlength=len(train),
        )
        near = []
        for row, count in zip(train, near_counts, strict=True):
            if count:
                with np.load(args.dataset / row["file"], allow_pickle=False) as cache:
                    surface = cache["surface"][rng.choice(len(cache["surface"]), count)]
                near.append(surface + rng.normal(0, 0.035, size=surface.shape))
        points = np.concatenate((rng.uniform(-1, 1, (uniform, 3)), *near))
        points = points.clip(-1, 1).astype(np.float32)
    occupied = np.empty((len(rows), len(points)), dtype=bool)
    sampled_rays = []
    silhouettes = []
    ray_rng = np.random.default_rng(2027)
    jobs = ((sources[row["digest"]], row["digest"]) for row in rows)
    cache = occupancy_cache_folder(args.occupancy_cache, points)
    executor = (
        ProcessPoolExecutor(
            max_workers=args.workers,
            initializer=init_occupancy_worker,
            initargs=(points, cache),
        )
        if args.workers
        else nullcontext()
    )
    with executor as pool:
        results = (
            pool.map(label_worker, jobs)
            if pool
            else (
                cached_occupancy(source, points, digest, cache)
                for source, digest in jobs
            )
        )
        for index, (row, labels) in enumerate(zip(rows, results, strict=True)):
            occupied[index] = labels
            if args.rays:
                with np.load(args.dataset / row["file"], allow_pickle=False) as cache:
                    dimensions = (
                        cache["view_dimensions"]
                        if "view_dimensions" in cache
                        else np.repeat(cache["view_sizes"][:, None], 2, axis=1)
                    )
                    rays, masks = zip(
                        *(
                            view_rays(rgb, size, cam, ray_rng)
                            for rgb, size, cam in zip(
                                cache["images"], dimensions, cache["view_cameras"]
                            )
                        )
                    )
                sampled_rays.append(np.stack(rays))
                silhouettes.append(np.stack(masks))
            print(
                row["split"], sources[row["digest"]].stem, int(labels.sum()), flush=True
            )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    ray_arrays = {}
    if args.rays:
        ray_arrays = {
            "ray_points": np.stack(sampled_rays),
            "ray_foreground": np.stack(silhouettes),
        }
    with args.output.open("xb") as stream:
        np.savez_compressed(
            stream,
            points=points,
            occupied=occupied,
            digests=np.array([row["digest"] for row in rows]),
            manifest_sha256=file_digest(manifest_path),
            reference_containment=CONTAINMENT_METHOD,
            uniform_only=args.uniform_only,
            probe_seed=args.seed,
            **ray_arrays,
        )


if __name__ == "__main__":
    main()
