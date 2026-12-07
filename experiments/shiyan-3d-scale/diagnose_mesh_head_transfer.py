"""Replay fixed and held-out photos while disabling individual mesh corrections."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path
from statistics import mean
from unittest.mock import patch

import numpy as np
import torch

from audit_exported_geometry import input_and_truth
from evaluate import REFERENCE_UNIFORM_POINT_COUNT
from native_codec import decode_geometry
from shape_codec import (
    codec_from_checkpoint,
    encode_view_prefixes,
    fixed_training_view_indices,
    fixed_training_view_pool,
    image_encoder_from_checkpoint,
    sample_mesh_lattice,
    sample_volume_logits,
)
from shiyan.three_d.data import file_digest, image_tensor, write_json
from shiyan.three_d.mesh_head import mesh_head_from_checkpoint, resize_lattice


VIEWS = (1, 8)


def read_audit(path, source, checkpoint):
    data = json.loads(path.read_text())
    assert data["view_source"] == source
    assert Path(data["geometry_checkpoint"]).resolve() == checkpoint.resolve()
    assert data["resolution"] == 256 and data["mesh_compact_bounds"]
    assert data["uniform_probe_seed"] == 28104
    rows = {row["asset"]: row for row in data["rows"]}
    assert len(rows) == len(data["rows"])
    return rows


def score(predicted, truth):
    intersection = int((predicted & truth).sum())
    count = int(predicted.sum())
    reference = int(truth.sum())
    return {
        "predicted": count,
        "reference": reference,
        "intersection": intersection,
        "iou": intersection / (count + reference - intersection),
    }


def measure(head, volume, detail, coordinates, truth, world_bands=()):
    bounds = head.mesh_bounds(volume)
    fields, offsets = head.refined_lattice(volume, 256, bounds=bounds, detail=detail)

    def occupancy(scalar, displacement):
        values = sample_mesh_lattice((scalar, displacement, bounds), coordinates)
        return score(values[0] > 0, truth)

    corrected = sample_mesh_lattice((fields, offsets, bounds), coordinates)[0]
    zero_offsets = torch.zeros_like(offsets)
    scores = {
        "learned": score(corrected > 0, truth),
        "without_displacement": occupancy(fields, zero_offsets),
    }
    del fields, offsets
    with patch.object(head, "world_logit_basis", None):
        base = head.refined_lattice(volume, 256, bounds=bounds, detail=detail)
        if world_bands:
            field, slope = sample_mesh_lattice(
                (*base, bounds), coordinates, return_slope=True
            )
            signed = field[0]
            distance = signed.abs() / slope[0].clamp_min(25)
            for band in world_bands:
                weight = (2 - distance / band).clamp(0, 1)
                prediction = torch.lerp(signed, corrected, weight) > 0
                scores[f"world_band_{band:g}"] = score(prediction, truth)
        else:
            signed = sample_mesh_lattice((*base, bounds), coordinates)[0]
        scores["without_world_basis"] = score(signed > 0, truth)
        del base
    with patch.multiple(
        head,
        world_logit_basis=None,
        spatial_basis=None,
        surface_offset_basis=None,
        surface_offset_groups=(),
    ):
        scores["without_spatial_bases"] = occupancy(
            *head.refined_lattice(volume, 256, bounds=bounds, detail=detail)
        )
    raw = head.close_lattice(
        resize_lattice(volume, 256, bounds=bounds)[:, 0], bounds=bounds
    )
    scores["raw_compact"] = occupancy(raw, zero_offsets)
    in_box = ((coordinates >= bounds[:, :1]) & (coordinates <= bounds[:, 1:])).all(-1)
    scores["reference_fraction_in_box"] = float(in_box[0, truth].float().mean())
    return scores


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset", "checkpoint", "fixed", "held-out", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--world-bands", type=float, nargs="+", default=())
    args = parser.parse_args()
    if args.output.exists():
        parser.error("use a new report path")
    if any(not np.isfinite(band) or band <= 0 for band in args.world_bands):
        parser.error("world bands must be finite and positive")
    aud = {
        "fixed": read_audit(args.fixed, "fixed-training", args.checkpoint),
        "held_out": read_audit(args.held_out, "held-out", args.checkpoint),
    }
    device = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(0.17)
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    manifest_file = args.dataset / "manifest.json"
    manifest = json.loads(manifest_file.read_text())
    assert state["fixed_training_examples"] == file_digest(manifest_file)
    encoder = image_encoder_from_checkpoint(state).to(device).eval()
    encoder.load_state_dict(state["encoder"])
    codec = codec_from_checkpoint(state).to(device).eval()
    codec.load_state_dict(state["codec"])
    head = mesh_head_from_checkpoint(state).to(device).eval()
    assert head.world_logit_basis is not None and head.spatial_basis is not None
    center, scale = (x.to(device) for x in state["normalization"])
    sources = {
        row["digest"]: Path(row["path"])
        for row in json.loads((args.dataset / "preparation.json").read_text())[
            "sources"
        ]
    }
    jobs = []
    settings = (
        manifest["image_size"],
        8,
        manifest.get("render_min_size", manifest["image_size"]),
        manifest.get("vary_camera", False),
        manifest.get("vary_aspect", False),
    )
    for index, row in enumerate(manifest["assets"]):
        if row["split"] != "train":
            continue
        path = sources[row["digest"]]
        fixed_indices = fixed_training_view_indices(
            len(jobs), fixed_training_view_pool(manifest)
        )
        assert (
            fixed_indices.tolist() == aud["fixed"][path.stem]["prepared_view_indices"]
        )
        job = (
            index,
            row["digest"],
            path,
            settings,
            {},
            False,
            REFERENCE_UNIFORM_POINT_COUNT,
            None,
        )
        jobs.append((job, args.dataset / row["file"], fixed_indices))
    assert len(jobs) == 50
    assert (
        {job[2].stem for job, _, _ in jobs}
        == aud["fixed"].keys()
        == aud["held_out"].keys()
    )
    rows = []
    with ProcessPoolExecutor(
        max_workers=3, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        for (job, cache, indices), (held_photos, points, labels, _) in zip(
            jobs, pool.map(input_and_truth, (job for job, _, _ in jobs)), strict=True
        ):
            asset = job[2].stem
            with np.load(cache, allow_pickle=False) as data:
                fixed_photos = data["images"][indices]
            xyz = torch.as_tensor(points, device=device)[None]
            truth = torch.as_tensor(labels, device=device)
            row = {"asset": asset}
            for kind, photos in (("fixed", fixed_photos), ("held_out", held_photos)):
                images = torch.stack([image_tensor(photo) for photo in photos])[
                    None
                ].to(device)
                row[kind] = {}
                for count, code in encode_view_prefixes(
                    encoder, images, VIEWS, state["object_frame"]
                ).items():
                    volume, detail = decode_geometry(codec, code * scale + center)
                    raw = score(sample_volume_logits(volume, xyz)[0] > 0, truth)
                    expected = aud[kind][asset]["results"][count - 1][
                        "replayed_field_occupancy"
                    ]
                    assert raw["reference"] == expected["reference"], (
                        asset,
                        kind,
                        count,
                    )
                    assert all(
                        abs(raw[k] - expected[k]) <= 1
                        for k in ("predicted", "intersection")
                    ), (asset, kind, count, raw, expected)
                    row[kind][str(count)] = dict(
                        measure(head, volume, detail, xyz, truth, args.world_bands),
                        raw=raw,
                    )
            rows.append(row)
            print(
                json.dumps({"assets_evaluated": len(rows), "asset": asset}), flush=True
            )
    summary = {}
    for kind in aud:
        summary[kind] = {}
        for count in map(str, VIEWS):
            results = [row[kind][count] for row in rows]
            summary[kind][count] = {
                key: mean(
                    item[key]["iou"] if isinstance(item[key], dict) else item[key]
                    for item in results
                )
                for key in results[0]
            }
    write_json(
        args.output,
        {
            "checkpoint": str(args.checkpoint),
            "assets": len(rows),
            "world_bands": list(args.world_bands),
            "summary": summary,
            "rows": rows,
        },
    )


if __name__ == "__main__":
    main()
