"""Render alternate appearances and optional camera elevations for fixed training views."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from shiyan.three_d.assets import Asset
from shiyan.three_d.data import file_digest, fit_image


def render_fixed_views(asset, cameras, dimensions, image_size, rng):
    images = []
    for (yaw, pitch, distance, *target), (width, height) in zip(
        cameras, dimensions, strict=True
    ):
        image = asset.render(
            int(width),
            yaw,
            pitch,
            rng,
            distance=distance,
            target=target,
            height=int(height),
        )
        images.append(np.asarray(fit_image(Image.fromarray(image), image_size)))
    return np.stack(images)


def prepare_rerender(job):
    source, digest, prepared, indices, size, seed, output, elevation = job
    with np.load(prepared, allow_pickle=False) as cache:
        cameras = cache["view_cameras"][indices]
        dimensions = cache["view_dimensions"][indices]
    if elevation is not None:
        elevation_rng = np.random.default_rng([seed, int(digest[:8], 16), 1])
        cameras[:, 1] = elevation_rng.uniform(*elevation, len(indices))
    images = render_fixed_views(
        Asset(source),
        cameras,
        dimensions,
        size,
        np.random.default_rng([seed, int(digest[:8], 16)]),
    )
    temporary = output / f"{digest}.tmp.npz"
    np.savez_compressed(
        temporary,
        images=images,
        indices=indices,
        cameras=cameras,
        dimensions=dimensions,
    )
    temporary.replace(output / f"{digest}.npz")
    return digest


class FixedViewRerenders:
    def __init__(self, path, manifest, rows, image_size):
        self.path = path
        self.image_size = image_size
        self.digests = [row["digest"] for row, _ in rows]
        metadata = json.loads((path / "manifest.json").read_text())
        self.changes_elevation = metadata.get("elevation_degrees") is not None
        if (
            metadata["source_manifest_sha256"] != file_digest(manifest)
            or metadata["image_size"] != image_size
            or metadata["digests"] != self.digests
        ):
            raise ValueError("alternate appearances must match the training manifest")

    def images(self, index, expected_indices):
        return self.load(index, expected_indices)[0]

    def load(self, index, expected_indices):
        with np.load(
            self.path / f"{self.digests[index]}.npz", allow_pickle=False
        ) as cache:
            images = cache["images"]
            if (
                images.shape != (8, self.image_size, self.image_size, 3)
                or images.dtype != np.uint8
                or not np.array_equal(cache["indices"], expected_indices)
            ):
                raise ValueError(
                    "alternate appearances must match the fixed view order"
                )
            views = torch.from_numpy(images).permute(0, 3, 1, 2).float() / 127.5 - 1
            if self.changes_elevation:
                return views, cache["cameras"], cache["dimensions"]
            return views, None, None


def main():
    from shape_codec import fixed_training_view_indices, fixed_training_view_pool

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--elevation-degrees", type=float, nargs=2)
    args = parser.parse_args()
    if args.seed < 0 or args.workers < 1 or args.output.exists():
        parser.error("use a new output, a nonnegative seed and positive worker count")
    elevation = None
    if args.elevation_degrees is not None:
        low, high = args.elevation_degrees
        if not -85 <= low < high <= 85:
            parser.error("use an increasing elevation range within ±85°")
        elevation = np.deg2rad((low, high))
    manifest_path = args.dataset / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    rows = [row for row in manifest["assets"] if row["split"] == "train"]
    digests = [row["digest"] for row in rows]
    if not rows or len(set(digests)) != len(digests):
        parser.error("training split must contain distinct assets")
    source_rows = json.loads((args.dataset / "preparation.json").read_text())["sources"]
    sources = {row["digest"]: Path(row["path"]) for row in source_rows}
    size, pool = manifest["image_size"], fixed_training_view_pool(manifest)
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
            elevation,
        )
        for index, row in enumerate(rows)
    )
    with ProcessPoolExecutor(max_workers=args.workers) as workers:
        for index, _ in enumerate(workers.map(prepare_rerender, jobs), 1):
            if index % 50 == 0 or index == len(rows):
                print(json.dumps({"rendered": index, "total": len(rows)}), flush=True)
    metadata = args.output / "manifest.json.tmp"
    metadata.write_text(
        json.dumps(
            {
                "source_manifest_sha256": file_digest(manifest_path),
                "image_size": size,
                "seed": args.seed,
                "digests": digests,
                "elevation_degrees": args.elevation_degrees,
            }
        )
        + "\n"
    )
    metadata.replace(args.output / "manifest.json")


if __name__ == "__main__":
    main()
