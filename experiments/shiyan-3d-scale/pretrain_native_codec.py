"""Pretrain a native shape codec and score it on independent mesh probes."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from diagnose_geometry_codec import load_grid, probes
from evaluate import occupancy_iou
from grid_boundary_supervision import GridBoundaryTargets, boundary_grid_loss
from native_codec import NativeShapeCodec
from shape_codec import (
    occupancy_mass_loss,
    sample_volume_logits,
    surface_bracket_loss,
    uniform_probe_loss,
    volume_loss,
)
from shiyan.three_d.checkpoint import save_checkpoint
from shiyan.three_d.data import file_digest, write_json
from uniform_geometry_probes import UniformGeometryProbes


def train_codec(
    codec,
    labels,
    targets,
    digests,
    args,
    device,
    boundary_targets=None,
    probes=None,
    encoder_inputs=None,
):
    generator = torch.Generator().manual_seed(20261)
    optimizer = torch.optim.AdamW(codec.parameters(), lr=args.lr)
    for epoch in range(args.epochs):
        loss_values = []
        boundary_values = []
        probe_values = []
        for indices in torch.randperm(len(digests), generator=generator).split(
            args.batch_size
        ):
            batch = [digests[i] for i in indices]
            occupancy = (
                torch.cat([labels[digest] for digest in batch]).to(device).float()
            )
            xyz, sdf = zip(*(targets[digest] for digest in batch), strict=True)
            probes_by_row = torch.from_numpy(np.stack(xyz)).to(device)
            distance_by_row = torch.from_numpy(np.stack(sdf)).to(device)
            inputs = (
                occupancy
                if encoder_inputs is None
                else torch.cat([encoder_inputs[digest] for digest in batch])
                .to(device)
                .float()
            )
            volume = codec.decode(codec.encode(inputs))
            loss = (
                volume_loss(volume, occupancy)
                + 0.45 * surface_bracket_loss(volume, probes_by_row, distance_by_row)
                + 0.1 * occupancy_mass_loss(volume, occupancy)
            )
            if boundary_targets is not None:
                grid_cost = boundary_grid_loss(
                    volume, *boundary_targets[indices.to(device)]
                )
                loss = loss + args.grid_boundary_weight * grid_cost
                boundary_values.append(grid_cost.detach())
            if probes is not None:
                points, occupied = probes.draw(indices.to(device))
                probe_cost = uniform_probe_loss(
                    sample_volume_logits(volume, points), occupied
                )
                loss = loss + args.uniform_probe_weight * probe_cost
                probe_values.append(probe_cost.detach())
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            loss_values.append(loss.detach())
        if (epoch + 1) % 5 == 0 or epoch + 1 == args.epochs:
            metrics = {
                "epoch": epoch + 1,
                "loss": float(torch.stack(loss_values).mean()),
            }
            if boundary_values:
                metrics["grid_boundary_loss"] = float(
                    torch.stack(boundary_values).mean()
                )
            if probe_values:
                metrics["uniform_probe_loss"] = float(torch.stack(probe_values).mean())
            print(json.dumps(metrics), flush=True)


@torch.inference_mode()
def measure(codec, encoder_inputs, entries, sources, device, workers):
    jobs = [(index, sources[row["digest"]]) for index, row in entries]
    results = []
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        for (_, row), (points, truth) in zip(
            entries, pool.map(probes, jobs), strict=True
        ):
            inputs = encoder_inputs[row["digest"]].to(device).float()
            field = codec.decode(codec.encode(inputs))
            logits = sample_volume_logits(
                field, torch.from_numpy(points)[None].to(device)
            )[0]
            iou = occupancy_iou(logits.cpu().numpy() > 0, truth)
            results.append({"digest": row["digest"], "split": row["split"], "iou": iou})
            if len(results) % 100 == 0 or len(results) == len(entries):
                print(
                    json.dumps({"evaluated": len(results), "total": len(entries)}),
                    flush=True,
                )
    summary = {}
    for split in ("train", "val"):
        values = [
            row["iou"]
            for row in results
            if row["split"] == split and row["iou"] is not None
        ]
        summary[split] = {
            "mean_iou": mean(values),
            "meeting_0_9": sum(v >= 0.9 for v in values),
            "assets": len(values),
        }
    return summary, results


def load_encoder_grid(path, manifest_path, labels, side):
    with np.load(path, allow_pickle=False) as data:
        keys = data["digests"].tolist()
        values = data["inputs"]
        if (
            data["manifest_sha256"].item() != file_digest(manifest_path)
            or data["grid_size"].item() != side
            or len(keys) != len(labels)
            or set(keys) != set(labels)
            or values.shape != (len(keys), side**3)
            or values.dtype != np.float16
            or not np.isfinite(values).all()
            or values.min() < 0
            or values.max() > 1
        ):
            raise ValueError(
                "shape encoder inputs must cover the matching anchor grids"
            )
    return {
        key: torch.from_numpy(row).view(1, 1, side, side, side)
        for key, row in zip(keys, values, strict=True)
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--anchors", type=Path, required=True)
    parser.add_argument("--encoder-grid", type=Path)
    parser.add_argument("--surface-brackets", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--from-checkpoint", type=Path)
    parser.add_argument("--latent-side", type=int, choices=(8, 16), default=8)
    parser.add_argument("--grid-boundary-targets", type=Path)
    parser.add_argument("--grid-boundary-weight", type=float, default=0.75)
    parser.add_argument("--uniform-probes", type=Path)
    parser.add_argument("--uniform-probe-weight", type=float, default=0.65)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if (
        min(args.epochs, args.batch_size, args.workers) < 1
        or (args.output / "model.pt").exists()
        or not np.isfinite(args.lr)
        or args.lr <= 0
        or not np.isfinite(args.grid_boundary_weight)
        or args.grid_boundary_weight <= 0
        or not np.isfinite(args.uniform_probe_weight)
        or args.uniform_probe_weight <= 0
    ):
        parser.error("use positive training settings and a new output")
    manifest_path = args.dataset / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    entries = list(enumerate(manifest["assets"]))
    sources = {
        row["digest"]: Path(row["path"])
        for row in json.loads((args.dataset / "preparation.json").read_text())[
            "sources"
        ]
    }
    side, labels = load_grid(args.anchors)
    if side != 128 or any(row["digest"] not in labels for _, row in entries):
        parser.error("native training requires a complete 128³ label archive")
    encoder_inputs = (
        load_encoder_grid(args.encoder_grid, manifest_path, labels, side)
        if args.encoder_grid
        else None
    )
    with np.load(args.surface_brackets, allow_pickle=False) as archive:
        targets = dict(
            zip(
                archive["digests"].tolist(),
                zip(archive["points"], archive["sdf"], strict=True),
                strict=True,
            )
        )
    train_rows = [row for _, row in entries if row["split"] == "train"]
    train = [row["digest"] for row in train_rows]
    if any(digest not in targets for digest in train):
        parser.error("every training asset requires surface brackets")
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
    boundary_targets = (
        GridBoundaryTargets(
            args.grid_boundary_targets, manifest_path, train, side, device
        )
        if args.grid_boundary_targets
        else None
    )
    probes = None
    if args.uniform_probes:
        probes = UniformGeometryProbes(
            args.uniform_probes,
            manifest_path,
            [(row, "mesh") for row in train_rows],
            8192,
            device,
        )
    codec = NativeShapeCodec(args.latent_side).to(device)
    if args.from_checkpoint:
        source = torch.load(args.from_checkpoint, map_location="cpu", weights_only=True)
        if (
            not source.get("native_grid")
            or source["grid_size"] != side
            or source.get("native_latent_side", 8) != args.latent_side
        ):
            parser.error(
                "initial checkpoint must match the native codec and latent size"
            )
        if (
            source.get("geometry_encoder_input") == "boundary-distance"
            and not args.encoder_grid
        ):
            parser.error("the checkpoint requires boundary-distance encoder grids")
        codec.load_state_dict(source["codec"])
    train_codec(
        codec,
        labels,
        targets,
        train,
        args,
        device,
        boundary_targets,
        probes,
        encoder_inputs,
    )
    args.output.mkdir(parents=True, exist_ok=True)
    save_checkpoint(
        args.output / "model.pt",
        {
            "codec": codec.state_dict(),
            "grid_size": side,
            "native_grid": True,
            "native_latent_side": args.latent_side,
            "geometry_encoder_input": "boundary-distance"
            if encoder_inputs
            else "occupancy",
        },
    )
    summary, scores = measure(
        codec.eval(), encoder_inputs or labels, entries, sources, device, args.workers
    )
    write_json(
        args.output / "metrics.json",
        {
            "summary": summary,
            "assets": scores,
            "encoder_grid": str(args.encoder_grid) if args.encoder_grid else None,
        },
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
