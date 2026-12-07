"""Label sampled lattice sites near the physical surface with signed distances."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from math import prod
from pathlib import Path

import numpy as np
from scipy.ndimage import maximum_filter, minimum_filter
from trimesh.proximity import closest_point
from trimesh.sample import sample_surface

from shiyan.three_d.assets import Asset
from shiyan.three_d.data import file_digest


def select_sites(occupied, count, rng):
    near_inside = maximum_filter(occupied, size=3, mode="nearest")
    near_outside = ~minimum_filter(occupied, size=3, mode="nearest")
    boundary = near_inside & near_outside
    sites = []
    for mask, size in ((occupied, count // 2), (~occupied, count - count // 2)):
        pool = np.flatnonzero(boundary & mask)
        if not len(pool):
            raise ValueError("grid has no occupied-to-empty boundary")
        sites.append(rng.choice(pool, size, replace=len(pool) < size))
    return np.concatenate(sites).astype(np.int32)


def label_sites(job):
    source, side, occupied, count, seed = job
    sites = select_sites(occupied, count, np.random.default_rng(seed))
    return sites, signed_site_distances(Asset(source).solid, occupied, sites, side)


def lattice_points(sites, shape, bounds=None):
    if isinstance(shape, int):
        shape = (shape,) * 3
    coordinates = np.column_stack(np.unravel_index(sites, shape))
    points = coordinates * (2 / (np.asarray(shape) - 1)) - 1
    if bounds is not None:
        lower, upper = bounds
        points = lower + (points + 1) * ((upper - lower) / 2)
    return points


def label_surface_sites(job):
    source, shape, surface_brackets, count, seed = job
    surface_points = surface_brackets.reshape(-1, 3)
    return label_near_surface_sites(Asset(source), shape, surface_points, count, seed)


def label_sampled_surface_sites(job):
    source, shape, surface_samples, count, seed = job
    asset = Asset(source)
    points, _ = sample_surface(asset.solid, surface_samples, seed=seed)
    return label_near_surface_sites(asset, shape, points, count, seed)


def label_near_surface_sites(asset, shape, points, count, seed, *, bounds=None):
    rng = np.random.default_rng(seed)
    upper = np.asarray(shape) - 1
    if bounds is not None:
        lower, high = bounds
        points = points[((points >= lower) & (points <= high)).all(axis=1)]
        points = (points - lower) * (2 / (high - lower)) - 1
    cells = np.floor((points + 1) * upper / 2)
    corners = np.indices((2, 2, 2)).reshape(3, 8).T
    candidates = (cells[:, None] + corners).clip(0, upper).astype(np.int64)
    candidates = np.unique(np.ravel_multi_index(candidates.reshape(-1, 3).T, shape))
    candidates = rng.choice(candidates, min(len(candidates), 3 * count), replace=False)
    occupied = asset.contains(lattice_points(candidates, shape, bounds))
    selected = []
    for mask, size in ((occupied, count // 2), (~occupied, count - count // 2)):
        choices = np.flatnonzero(mask)
        if not len(choices):
            raise ValueError("surface corners do not span both signs")
        selected.append(rng.choice(choices, size, replace=len(choices) < size))
    selected = np.concatenate(selected)
    sites = candidates[selected].astype(np.int32)
    return sites, site_distances(asset.solid, sites, occupied[selected], shape, bounds)


def signed_site_distances(mesh, occupied, sites, side):
    return site_distances(mesh, sites, occupied.reshape(-1)[sites], side)


def site_distances(mesh, sites, occupied, shape, bounds=None):
    if not len(sites):
        return np.empty(0, dtype=np.float32)
    unique, first, inverse = np.unique(sites, return_index=True, return_inverse=True)
    points = lattice_points(unique, shape, bounds)
    unsigned = np.concatenate(
        [
            closest_point(mesh, points[i : i + 128])[1]
            for i in range(0, len(points), 128)
        ]
    )
    signed = np.where(occupied[first], -unsigned, unsigned)
    if not np.isfinite(signed).all():
        raise ValueError("nonfinite signed distance at an occupied-grid boundary")
    return signed[inverse].astype(np.float32)


def load_anchors(path, digest, side):
    with np.load(path, allow_pickle=False) as archive:
        if str(archive["manifest_sha256"]) != digest:
            raise ValueError("anchor manifest does not match --dataset")
        points = archive["points"]
        if points.shape != (side**3, 3):
            raise ValueError(f"expected {side}³ anchors")
        axis = np.linspace(-1, 1, side, dtype=np.float32)
        lattice = points.reshape(side, side, side, 3)
        if not (
            np.allclose(lattice[..., 0], axis[:, None, None])
            and np.allclose(lattice[..., 1], axis[None, :, None])
            and np.allclose(lattice[..., 2], axis[None, None, :])
        ):
            raise ValueError("expected regular XYZ-ordered anchor coordinates")
        names = archive["digests"].tolist()
        raw_occupied = archive["occupied"]
        if raw_occupied.dtype != bool or raw_occupied.shape != (len(names), side**3):
            raise ValueError("anchor labels must contain a binary lattice per asset")
        return names, raw_occupied.reshape(-1, side, side, side)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--anchors", type=Path)
    source.add_argument("--surface-brackets", type=Path)
    source.add_argument("--surface-samples", type=int)
    size = parser.add_mutually_exclusive_group()
    size.add_argument("--grid-size", type=int)
    size.add_argument("--grid-shape", type=int, nargs=3)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--points", type=int, default=4096)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    side = 128 if args.grid_size is None else args.grid_size
    shape = tuple(args.grid_shape) if args.grid_shape else (side,) * 3
    if args.points < 2 or args.workers < 1 or args.output.exists():
        parser.error(
            "use a new output, at least two points and a positive worker count"
        )
    if args.surface_samples is not None and args.surface_samples < 2:
        parser.error("sample at least two surface points")
    if min(shape) < 2 or prod(shape) - 1 > np.iinfo(np.int32).max:
        parser.error("grid size must fit the signed 32-bit lattice indices")
    if args.anchors and len(set(shape)) != 1:
        parser.error("rectangular lattices require surface brackets")
    manifest_path = args.dataset / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    digest = file_digest(manifest_path)
    sources = {
        row["digest"]: Path(row["path"])
        for row in json.loads((args.dataset / "preparation.json").read_text())[
            "sources"
        ]
    }
    train = [row["digest"] for row in manifest["assets"] if row["split"] == "train"]
    if args.anchors:
        names, targets = load_anchors(args.anchors, digest, shape[0])
        label = label_sites
    elif args.surface_brackets:
        with np.load(args.surface_brackets, allow_pickle=False) as archive:
            names, targets = archive["digests"].tolist(), archive["points"]
        if (
            targets.ndim != 4
            or targets.shape[0] != len(names)
            or not targets.shape[1]
            or targets.shape[-2:] != (3, 3)
            or not np.isfinite(targets).all()
        ):
            parser.error("invalid surface bracket points")
        label = label_surface_sites
    else:
        names, targets = train, [args.surface_samples] * len(train)
        label = label_sampled_surface_sites
    indices = {name: i for i, name in enumerate(names)}
    if not train or len(indices) != len(names) or not set(train).issubset(indices):
        parser.error(
            "input targets must cover every training asset with unique digests"
        )
    lattice = shape[0] if args.anchors else shape
    jobs = (
        (sources[key], lattice, targets[indices[key]], args.points, int(key[:8], 16))
        for key in train
    )
    sites = np.empty((len(train), args.points), dtype=np.int32)
    distances = np.empty_like(sites, dtype=np.float32)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i, row in enumerate(pool.map(label, jobs)):
            sites[i], distances[i] = row
            if (i + 1) % 50 == 0 or i + 1 == len(train):
                print(json.dumps({"prepared": i + 1, "total": len(train)}), flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    metadata = (
        {"grid_shape": shape} if len(set(shape)) != 1 else {"grid_size": shape[0]}
    )
    with args.output.open("xb") as output:
        np.savez_compressed(
            output,
            digests=np.array(train),
            indices=sites,
            sdf=distances,
            manifest_sha256=digest,
            **metadata,
        )


if __name__ == "__main__":
    main()
