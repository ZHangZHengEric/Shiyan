"""Score spatial alignment of geometry queries and photo patches on held-out views."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from diagnose_view_spread import cached_assets
from evaluate import read_reference
from object_frame import frame_objects
from prepare_surface_maps import visible_hits
from shape_codec import image_encoder_from_checkpoint
from shiyan.three_d.assets import Asset
from shiyan.three_d.data import file_digest, image_tensor, write_json


REFERENCE_SIDE = 32


def reference(job):
    source, cache, size = job
    _, _, _, _, _, (photos, _, dimensions, cameras) = read_reference(cache)
    order = np.random.default_rng(114).permutation(len(photos))
    asset = Asset(source)
    hits = [
        visible_hits(asset, dimensions[i], cameras[i], size, REFERENCE_SIDE)[:2]
        for i in order
    ]
    return source.stem, photos[order], hits


def cell_centers(side, device):
    return (torch.arange(side, device=device) + 0.5) * (2 / side) - 1


def photo_support(hits, context, queries, patch_side):
    """Assign unwarped hit coordinates to tokens after the same RGB crop."""
    device = queries.device
    axis = cell_centers(REFERENCE_SIDE, device)
    y, x = torch.meshgrid(axis, axis, indexing="ij")
    centers = torch.stack((x, y), dim=-1).reshape(-1, 2)
    radius = (3.0**0.5) / round(len(queries) ** (1 / 3))
    positive, foreground = [], []
    for (xyz, indices), crop in zip(hits, context, strict=True):
        xy = centers[torch.as_tensor(indices, dtype=torch.long, device=device)]
        xy = (xy - crop[:2]) / crop[2].exp()
        pixels = ((xy + 1) * (patch_side / 2)).floor().long()
        usable = ((pixels >= 0) & (pixels < patch_side)).all(dim=-1)
        keys = pixels[usable, 1] * patch_side + pixels[usable, 0]
        points = torch.as_tensor(xyz, device=device, dtype=queries.dtype)[usable]
        tokens = torch.zeros(patch_side**2, dtype=torch.bool, device=device)
        tokens[keys] = True
        nearby = torch.cdist(queries, points) <= radius
        counts = torch.zeros((len(queries), patch_side**2), device=device)
        counts.scatter_add_(1, keys.expand(len(queries), -1), nearby.to(counts.dtype))
        positive.append(counts > 0)
        foreground.append(tokens)
    return torch.cat(positive, dim=1), torch.cat(foreground)


def alignment(weights, positive, foreground):
    eligible = positive.any(dim=-1)
    if not eligible.any():
        raise ValueError("no reference queries have visible patch support")
    weights, positive = weights[eligible], positive[eligible]
    local_count = positive.sum(-1)
    local_mass = (weights * positive).sum(-1)
    foreground_mass = (weights * foreground).sum(-1)
    return {
        "supported_queries": int(eligible.sum()),
        "local_attention_mass": float(local_mass.mean()),
        "local_mass_given_foreground": float(
            (local_mass / foreground_mass.clamp_min(1e-12)).mean()
        ),
        "local_uniform_foreground_mass": float((local_count / foreground.sum()).mean()),
        "local_uniform_image_mass": float((local_count / len(foreground)).mean()),
        "local_top1": float(
            positive.gather(1, weights.argmax(-1, keepdim=True)).float().mean()
        ),
        "foreground_attention_mass": float(foreground_mass.mean()),
    }


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset", "cache", "checkpoint", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    if args.workers < 1 or args.output.exists():
        parser.error("specify a new report and positive worker count")
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if not state.get("patch_photo_context") or not state.get("object_frame"):
        parser.error("expected a framed local-photo patch checkpoint")
    device = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(0.16)
    encoder = image_encoder_from_checkpoint(state).to(device).eval()
    encoder.load_state_dict(state["encoder"])
    patch = encoder.patch_refinement
    axis = cell_centers(patch.latent_size, device)
    queries = torch.cartesian_prod(axis, axis, axis)
    reads = [patch.read, *patch.repeated_reads]
    attention = []

    def request_weights(_, inputs, options):
        return inputs, {**options, "need_weights": True}

    def collect_weights(_, inputs, result):
        attention.append(result[1][0])

    for reader in reads:
        reader.attention.register_forward_pre_hook(request_weights, with_kwargs=True)
        reader.attention.register_forward_hook(collect_weights)

    manifest_path = args.dataset / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    sources = {
        row["digest"]: Path(row["path"])
        for row in json.loads((args.dataset / "preparation.json").read_text())[
            "sources"
        ]
    }
    heldout = [
        sources[row["digest"]] for row in manifest["assets"] if row["split"] == "val"
    ]
    by_name = {source.stem: source for source in heldout}
    caches = dict(cached_assets(args.dataset, "val", args.cache))
    if (
        len(heldout) != len(by_name)
        or len(caches) != 50
        or caches.keys() != by_name.keys()
    ):
        raise ValueError(
            "expected 50 unique held-out meshes and their saved photo sets"
        )
    jobs = [
        (source, caches[name], manifest["image_size"])
        for name, source in by_name.items()
    ]
    rows = []
    with ProcessPoolExecutor(
        max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        for name, photos, hits in pool.map(reference, jobs):
            images = torch.stack([image_tensor(photo) for photo in photos])[None].to(
                device
            )
            present = torch.ones(images.shape[:2], dtype=torch.bool, device=device)
            if len(photos) != 8:
                raise ValueError("expected 8 held-out photos per asset")
            framed, crop = frame_objects(images, present, return_context=True)
            positive, foreground = photo_support(hits, crop, queries, patch.patch_side)
            features, codes = encoder.encode_views(framed, present)
            scores = {}
            for count in (1, 2, 8):
                attention.clear()
                encoder.fuse_views(features[:count], codes[:count], present[:, :count])
                tokens = count * patch.patch_side**2
                if len(attention) != len(reads) or any(
                    weights.shape != (len(queries), tokens) for weights in attention
                ):
                    raise ValueError(
                        "patch attention does not match the RGB token grid"
                    )
                scores[str(count)] = [
                    alignment(weights, positive[:, :tokens], foreground[:tokens])
                    for weights in attention
                ]
            rows.append({"asset": name, "views": scores})
            if len(rows) % 5 == 0:
                print(
                    json.dumps({"scored": len(rows), "expected": len(jobs)}), flush=True
                )

    summary = {
        count: [
            {key: mean(row["views"][count][block][key] for row in rows) for key in keys}
            for block, keys in enumerate(rows[0]["views"][count])
        ]
        for count in rows[0]["views"]
    }
    write_json(
        args.output,
        {
            "assets": len(rows),
            "checkpoint_sha256": file_digest(args.checkpoint),
            "patch_side": patch.patch_side,
            "query_side": patch.latent_size,
            "manifest_sha256": file_digest(manifest_path),
            "summary": summary,
            "rows": rows,
        },
    )


if __name__ == "__main__":
    main()
