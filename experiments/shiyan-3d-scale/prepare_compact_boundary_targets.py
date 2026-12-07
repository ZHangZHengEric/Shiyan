"""Relabel training corners on the mesh head's compact coordinate lattice."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path

import numpy as np
import torch
from trimesh.sample import sample_surface

from grid_boundary_supervision import GridBoundaryTargets
from prepare_grid_boundary_targets import label_near_surface_sites
from shape_codec import (
    codec_from_checkpoint,
    encode_view_prefixes,
    fixed_training_view_indices,
    fixed_training_view_pool,
    image_encoder_from_checkpoint,
)
from shiyan.three_d.assets import Asset
from shiyan.three_d.data import file_digest, image_tensor
from shiyan.three_d.mesh_head import mesh_head_from_checkpoint


def relabel(job):
    source, shape, bounds, count, sample_count, seed = job
    asset = Asset(source)
    points, _ = sample_surface(asset.solid, sample_count, seed=seed)
    return label_near_surface_sites(asset, shape, points, count, seed, bounds=bounds)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset", "checkpoint", "audit", "targets", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--surface-samples", type=int, default=196608)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.output.exists() or min(args.workers, args.surface_samples) < 1:
        parser.error("use a new output path and positive sampling settings")

    manifest_path = args.dataset / "manifest.json"
    manifest_digest = file_digest(manifest_path)
    manifest = json.loads(manifest_path.read_text())
    records = [row for row in manifest["assets"] if row["split"] == "train"]
    digests = [row["digest"] for row in records]
    sources = {
        row["digest"]: Path(row["path"])
        for row in json.loads((args.dataset / "preparation.json").read_text())[
            "sources"
        ]
    }
    audit = json.loads(args.audit.read_text())
    rows = {row["asset"]: row for row in audit["rows"]}
    counts = list(range(1, 9))
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    resolution = state["mesh_training_resolution"]
    if (
        audit["split"] != "train"
        or audit["view_source"] != "fixed-training"
        or audit["view_counts"] != counts
        or not audit["mesh_coarse_displacement"]
        or audit["audited_assets"] != len(records)
        or {sources[key].stem for key in digests} != rows.keys()
        or audit["resolution"] != resolution
        or Path(audit["geometry_checkpoint"]).resolve() != args.checkpoint.resolve()
        or state["fixed_training_examples"] != manifest_digest
        or not state["mesh_compact_bounds"]
    ):
        parser.error("use a full fixed-photo audit of the compact mesh checkpoint")

    base = GridBoundaryTargets(args.targets, manifest_path, digests, resolution, "cpu")
    if base.bounds is not None:
        parser.error("use an original target archive on a regular lattice")
    sites = base.sites.numpy().astype(np.int32)
    distances = base.sdf.numpy().copy()
    bounds = np.broadcast_to([[-1] * 3, [1] * 3], (len(records), 2, 3)).astype(
        np.float32
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.13)
    codec = codec_from_checkpoint(state).to(device).eval()
    codec.load_state_dict(state["codec"])
    encoder = image_encoder_from_checkpoint(state).to(device).eval()
    encoder.load_state_dict(state["encoder"])
    head = mesh_head_from_checkpoint(state, coarse_displacement=True).to(device).eval()
    center, scale = (x.to(device) for x in state["normalization"])
    pool = fixed_training_view_pool(manifest)
    positions, jobs = [], []
    for i, row in enumerate(records):
        source = sources[row["digest"]]
        result = rows[source.stem]
        fixed = fixed_training_view_indices(i, pool)
        views = result["results"]
        if (
            fixed.tolist() != result["prepared_view_indices"]
            or [item["views"] for item in views] != counts
        ):
            raise ValueError(f"fixed-photo audit differs for {source.stem}")
        if all(
            min(item["dense_mesh_iou"], item["paired_mesh_iou"])
            >= (0.7 if item["views"] == 1 else 0.9)
            for item in views
        ):
            continue
        with np.load(args.dataset / row["file"], allow_pickle=False) as cache:
            photos = torch.stack([image_tensor(p) for p in cache["images"][fixed]])
        code = encode_view_prefixes(
            encoder, photos[None].to(device), (8,), state["object_frame"]
        )[8]
        predicted = (
            head.mesh_bounds(codec.decode(code * scale + center))[0].cpu().numpy()
        )
        if np.array_equal(bounds[i], predicted):
            continue
        bounds[i] = predicted
        positions.append(i)
        jobs.append(
            (
                source,
                base.shape,
                predicted,
                sites.shape[1],
                args.surface_samples,
                int(row["digest"][:8], 16),
            )
        )
    if not jobs:
        parser.error("the failing assets have no compact lattice to relabel")
    with ProcessPoolExecutor(
        max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")
    ) as executor:
        for i, (indices, sdf) in zip(
            positions, executor.map(relabel, jobs), strict=True
        ):
            sites[i], distances[i] = indices, sdf
            print(
                json.dumps(
                    {"asset": sources[digests[i]].stem, "bounds": bounds[i].tolist()}
                ),
                flush=True,
            )
    with args.output.open("xb") as output:
        np.savez_compressed(
            output,
            digests=digests,
            grid_shape=base.shape,
            indices=sites,
            sdf=distances,
            bounds=bounds,
            manifest_sha256=manifest_digest,
            source_checkpoint_sha256=file_digest(args.checkpoint),
        )


if __name__ == "__main__":
    main()
