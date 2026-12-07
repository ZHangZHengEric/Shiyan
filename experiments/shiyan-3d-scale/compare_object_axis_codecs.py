"""Compare world/local 16³ latents using the same true geometry and world probes."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from diagnose_geometry_codec import load_grid
from evaluate import occupancy_iou, reference_uniform_points
from native_codec import NativeShapeCodec
from shape_codec import (
    bracket_distance_loss,
    occupancy_mass_loss,
    sample_volume_logits,
    volume_loss,
)
from shiyan.three_d.assets import Asset, CONTAINMENT_METHOD
from shiyan.three_d.checkpoint import save_checkpoint
from shiyan.three_d.data import file_digest, write_json


def reference_probes(task):
    index, path, count = task
    points = reference_uniform_points(np.random.default_rng(28104 + index), count)
    asset = Asset(path)
    inside = np.concatenate(
        [asset.contains(points[i : i + 65536]) for i in range(0, len(points), 65536)]
    )
    return points, inside


def sample_in_world(volume, points, bounds):
    lo, hi = bounds.unbind(dim=1)
    coordinates = (2 * points - lo[:, None] - hi[:, None]) / (hi - lo)[:, None]
    return sample_volume_logits(volume, coordinates).masked_fill(
        coordinates.abs().amax(dim=-1) > 1, -12
    )


def train(labels, bounds, brackets, signed, args, device):
    torch.manual_seed(42)
    generator = torch.Generator().manual_seed(20261)
    codec = NativeShapeCodec(16).to(device)
    optimizer = torch.optim.AdamW(codec.parameters(), lr=0.001)
    for epoch in range(1, args.epochs + 1):
        objectives = []
        for indices in torch.randperm(len(labels), generator=generator).split(
            args.batch_size
        ):
            target = labels[indices].to(device).float()
            points = brackets[indices].to(device)
            distances = signed[indices].to(device)
            prediction = codec.decode(codec.encode(target))
            sampled = sample_in_world(
                prediction, points.flatten(1, 2), bounds[indices].to(device)
            )
            boundary = bracket_distance_loss(
                -0.02 * sampled.reshape_as(distances), distances
            )
            loss = (
                volume_loss(prediction, target)
                + 0.45 * boundary
                + 0.1 * occupancy_mass_loss(prediction, target)
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            objectives.append(loss.detach())
        if epoch in (1, args.epochs) or epoch % 10 == 0:
            print(
                json.dumps(
                    {"epoch": epoch, "loss": float(torch.stack(objectives).mean())}
                ),
                flush=True,
            )
    return codec.eval()


@torch.inference_mode()
def score(codecs, controls, jobs, assets, expected, workers, device):
    results = []
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        for i, ((points, occupied), name) in enumerate(
            zip(pool.map(reference_probes, jobs), assets, strict=True)
        ):
            if expected[name] != int(occupied.sum()):
                raise ValueError(
                    f"independent world probes differ from the OBJ audit for {name}"
                )
            points = torch.from_numpy(points)[None].to(device)
            row = {"asset": name, "reference_occupied": int(occupied.sum())}
            for mode, codec in codecs.items():
                labels, bounds = controls[mode]
                volume = codec.decode(
                    codec.encode(labels[i : i + 1].to(device).float())
                )
                logits = sample_in_world(volume, points, bounds[i : i + 1].to(device))[
                    0
                ]
                row[mode] = occupancy_iou(logits.cpu().numpy() > 0, occupied)
            results.append(row)
            if len(results) % 10 == 0:
                print(
                    json.dumps({"scored": len(results), "total": len(assets)}),
                    flush=True,
                )
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--world-grid", type=Path, required=True)
    parser.add_argument("--object-grid", type=Path, required=True)
    parser.add_argument("--brackets", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if args.output.exists() or min(args.epochs, args.batch_size, args.workers) < 1:
        parser.error(
            "use a new output directory and positive train/evaluation settings"
        )
    manifest = args.dataset / "manifest.json"
    entries = [
        (i, r["digest"])
        for i, r in enumerate(json.loads(manifest.read_text())["assets"])
        if r["split"] == "train"
    ]
    digests = [key for _, key in entries]
    sources = {
        r["digest"]: Path(r["path"])
        for r in json.loads((args.dataset / "preparation.json").read_text())["sources"]
    }
    names = [sources[key].stem for key in digests]
    audit = json.loads(args.audit.read_text())
    expected = {
        r["asset"]: r["results"][0]["dense_mesh_occupancy"]["reference"]
        for r in audit["rows"]
    }
    if (
        audit["split"] != "train"
        or set(expected) != set(names)
        or len(expected) != len(names)
    ):
        parser.error("the OBJ audit must cover the exact training split")
    manifest_digest = file_digest(manifest)
    with np.load(args.world_grid, allow_pickle=False) as archive:
        if archive["manifest_sha256"].item() != manifest_digest:
            parser.error("the world grid must belong to the same dataset")
    side, world = load_grid(args.world_grid)
    with np.load(args.object_grid, allow_pickle=False) as archive:
        bounds = archive["world_bounds"]
        bits = archive["packed_occupied"]
        if (
            side != 128
            or archive["grid_size"].item() != side
            or archive["coordinate_frame"].item() != "object_axes"
            or archive["manifest_sha256"].item() != manifest_digest
            or archive["reference_containment"].item() != CONTAINMENT_METHOD
            or archive["digests"].tolist() != digests
            or bits.shape != (len(digests), side**3 // 8)
            or bounds.shape != (len(digests), 2, 3)
            or not np.isfinite(bounds).all()
            or (bounds[:, 0] >= bounds[:, 1]).any()
            or not set(digests).issubset(world)
        ):
            parser.error(
                "grid archives must match the training split, coordinate frame, and 128³ resolution"
            )
        local = (
            np.unpackbits(bits, axis=1)
            .reshape(len(digests), 1, side, side, side)
            .astype(bool)
        )
    with np.load(args.brackets, allow_pickle=False) as archive:
        order = {key: i for i, key in enumerate(archive["digests"].tolist())}
        if len(order) != len(archive["digests"]) or set(order) != set(digests):
            parser.error("surface brackets must cover exactly the training assets")
        index = [order[key] for key in digests]
        brackets = torch.from_numpy(archive["points"][index]).float()
        signed = torch.from_numpy(archive["sdf"][index]).float()
        if (
            brackets.ndim != 4
            or brackets.shape[2:] != (3, 3)
            or signed.shape != brackets.shape[:-1]
        ):
            parser.error(
                "surface brackets must have three XYZ samples and signed distances"
            )
    controls = {
        "world": (
            torch.cat([world[k] for k in digests]),
            torch.tensor([-1.0, 1.0]).reshape(1, 2, 1).expand(len(digests), 2, 3),
        ),
        "object_axes": (torch.from_numpy(local), torch.from_numpy(bounds)),
    }
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.45)
    args.output.mkdir()
    codecs = {}
    for mode, (labels, bounds) in controls.items():
        print(json.dumps({"coordinate_frame": mode, "assets": len(labels)}), flush=True)
        codecs[mode] = train(labels, bounds, brackets, signed, args, device)
        save_checkpoint(
            args.output / (mode + ".pt"),
            {
                "codec": codecs[mode].state_dict(),
                "coordinate_frame": mode,
                "native_latent_side": 16,
            },
        )
    jobs = [(index, sources[key], audit["dense_probe_count"]) for index, key in entries]
    results = score(codecs, controls, jobs, names, expected, args.workers, device)
    summary = {
        mode: {
            "mean_iou": mean(r[mode] for r in results),
            "meeting_0_9": sum(r[mode] >= 0.9 for r in results),
        }
        for mode in codecs
    }
    write_json(
        args.output / "metrics.json",
        {"uses_reference_geometry": True, "summary": summary, "rows": results},
    )


if __name__ == "__main__":
    main()
