"""Prepare paired photos with identical rendering and different asset base color."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import permutations
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from shiyan.three_d.assets import Asset
from shiyan.three_d.data import file_digest, fit_image


CHANNEL_ORDERS = np.array(
    [order for order in permutations(range(3)) if order != (0, 1, 2)]
)


def render_pair(asset, cameras, dimensions, image_size, rng, recolor):
    control, changed = [], []
    for (yaw, pitch, distance, *target), (width, height) in zip(
        cameras, dimensions, strict=True
    ):
        before, after = asset.render(
            int(width),
            yaw,
            pitch,
            rng,
            distance=distance,
            target=target,
            height=int(height),
            recolor_base=recolor,
        )
        control.append(np.asarray(fit_image(Image.fromarray(before), image_size)))
        changed.append(np.asarray(fit_image(Image.fromarray(after), image_size)))
    return np.stack(control), np.stack(changed)


class FixedBaseColorPairs:
    def __init__(self, path, manifest, rows, image_size):
        self.path = path
        self.image_size = image_size
        self.digests = [row["digest"] for row, _ in rows]
        metadata = json.loads((path / "manifest.json").read_text())
        self.changes_camera = metadata.get("fixed_view_cache_sha256") is not None
        if (
            metadata["version"] != 1
            or metadata["source_manifest_sha256"] != file_digest(manifest)
            or metadata["image_size"] != image_size
            or metadata["digests"] != self.digests
        ):
            raise ValueError("base color pairs must match the training manifest")

    def load(self, index, expected_indices):
        with np.load(
            self.path / f"{self.digests[index]}.npz", allow_pickle=False
        ) as cache:
            before, after = cache["original"], cache["recolored"]
            order, gain = cache["order"], cache["gain"]
            if (
                before.shape != (8, self.image_size, self.image_size, 3)
                or after.shape != before.shape
                or before.dtype != after.dtype
                or before.dtype != np.uint8
                or order.shape != (3,)
                or sorted(order.tolist()) != [0, 1, 2]
                or gain.shape != (3,)
                or not np.isfinite(gain).all()
                or not ((gain >= 0.7) & (gain <= 1.15)).all()
                or not np.array_equal(cache["indices"], expected_indices)
            ):
                raise ValueError("invalid matching photos or base color transform")

        def tensor(rgb):
            return torch.from_numpy(rgb).permute(0, 3, 1, 2).float() / 127.5 - 1

        return (
            tensor(before),
            tensor(after),
            torch.from_numpy(order),
            torch.from_numpy(gain),
        )


def prepare(job):
    source, digest, prepared, indices, size, seed, output, alternate = job
    rng = np.random.default_rng([seed, int(digest[:8], 16)])
    order = CHANNEL_ORDERS[rng.integers(len(CHANNEL_ORDERS))]
    gain = rng.uniform(0.72, 1.12, size=3).astype(np.float32)
    expected = None
    if alternate is None:
        with np.load(prepared, allow_pickle=False) as cache:
            cameras = cache["view_cameras"][indices]
            dimensions = cache["view_dimensions"][indices]
    else:
        alternate_folder, lighting_seed = alternate
        with np.load(alternate_folder / f"{digest}.npz", allow_pickle=False) as cache:
            if not np.array_equal(indices, cache["indices"]):
                raise ValueError(f"alternate view order does not match {digest}")
            cameras, dimensions, expected = (
                cache["cameras"],
                cache["dimensions"],
                cache["images"],
            )
        rng = np.random.default_rng([lighting_seed, int(digest[:8], 16)])
    original, recolored = render_pair(
        Asset(source), cameras, dimensions, size, rng, (order, gain)
    )
    if expected is not None and not np.array_equal(original, expected):
        raise ValueError(f"could not reproduce alternate RGB photos for {digest}")
    path = output / f"{digest}.tmp.npz"
    np.savez_compressed(
        path,
        original=original,
        recolored=recolored,
        indices=indices,
        order=order,
        gain=gain,
    )
    path.replace(output / f"{digest}.npz")
    return digest, bool(np.any(original != recolored))


def main():
    from shape_codec import fixed_training_view_indices, fixed_training_view_pool

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--fixed-view-cache", type=Path)
    args = parser.parse_args()
    if args.seed < 0 or args.workers < 1 or args.output.exists():
        parser.error("use a new output, a nonnegative seed and positive worker count")
    manifest_path = args.dataset / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    rows = [row for row in manifest["assets"] if row["split"] == "train"]
    digests = [row["digest"] for row in rows]
    if not rows or len(set(digests)) != len(rows):
        parser.error("training split must contain distinct assets")
    sources = {
        row["digest"]: Path(row["path"])
        for row in json.loads((args.dataset / "preparation.json").read_text())[
            "sources"
        ]
    }
    size, pool = manifest["image_size"], fixed_training_view_pool(manifest)
    alternate = None
    alternate_digest = None
    if args.fixed_view_cache is not None:
        alternate_manifest = args.fixed_view_cache / "manifest.json"
        metadata = json.loads(alternate_manifest.read_text())
        if (
            metadata["source_manifest_sha256"] != file_digest(manifest_path)
            or metadata["digests"] != digests
            or metadata["image_size"] != size
        ):
            parser.error(
                "alternate views must match the dataset and training asset order"
            )
        alternate = (args.fixed_view_cache, metadata["seed"])
        alternate_digest = file_digest(alternate_manifest)
    args.output.mkdir(parents=True)
    jobs = (
        (
            sources[row["digest"]],
            row["digest"],
            args.dataset / row["file"],
            fixed_training_view_indices(index, pool),
            size,
            args.seed,
            args.output,
            alternate,
        )
        for index, row in enumerate(rows)
    )
    changed_count = 0
    with ProcessPoolExecutor(max_workers=args.workers) as workers:
        for index, (digest, changed) in enumerate(workers.map(prepare, jobs)):
            if digest != digests[index]:
                raise ValueError("base color pair preparation changed asset order")
            changed_count += changed
            if (index + 1) % 50 == 0:
                print(
                    json.dumps({"rendered": index + 1, "total": len(rows)}), flush=True
                )
    temporary = args.output / "manifest.json.tmp"
    temporary.write_text(
        json.dumps(
            {
                "version": 1,
                "source_manifest_sha256": file_digest(manifest_path),
                "image_size": size,
                "seed": args.seed,
                "digests": digests,
                "changed_assets": changed_count,
                "fixed_view_cache_sha256": alternate_digest,
            },
            indent=2,
        )
        + "\n"
    )
    temporary.replace(args.output / "manifest.json")


if __name__ == "__main__":
    main()
