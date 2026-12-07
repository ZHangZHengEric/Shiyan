"""Train RGB to predict a bounded object-coordinate mesh on the original cohort."""

import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path
from statistics import mean

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from audit_exported_geometry import measure_obj, passes_all_views
from compare_object_axis_codecs import reference_probes
from native_codec import NativeShapeCodec
from shape_codec import (
    codec_from_checkpoint,
    encode_view_prefixes,
    fixed_training_view_indices,
    fixed_training_view_pool,
    image_encoder_from_checkpoint,
    mesh_distance_bracket_loss,
    sample_mesh_lattice,
    uniform_probe_loss,
    volume_loss,
)
from shiyan.three_d.checkpoint import save_checkpoint
from shiyan.three_d.data import file_digest, image_tensor, write_json
from shiyan.three_d.mesh_head import mesh_head_from_checkpoint, predicted_mesh_bounds
from uniform_geometry_probes import UniformGeometryProbes


class ObjectAxisGeometry(nn.Module):
    def __init__(self, image_state, codec_state):
        super().__init__()
        self.encoder = image_encoder_from_checkpoint(image_state)
        self.encoder.load_state_dict(image_state["encoder"])
        self.codec = NativeShapeCodec(16)
        self.codec.load_state_dict(codec_state["codec"])
        self.mesh_head = mesh_head_from_checkpoint(
            image_state, coarse_displacement=True
        )
        self.object_frame = image_state.get("object_frame", False)
        self.box = nn.Sequential(nn.Linear(64, 128), nn.GELU(), nn.Linear(128, 6))
        nn.init.zeros_(self.box[-1].weight)
        nn.init.zeros_(self.box[-1].bias)
        self.register_buffer("center", torch.zeros(1, 32, 1, 1, 1))
        self.register_buffer("scale", torch.ones(1, 32, 1, 1, 1))

    def predict(self, code, prior_bounds=None):
        spatial = (2, 3, 4)
        stats = torch.cat(
            (code.mean(dim=spatial), code.std(dim=spatial, unbiased=False)), dim=1
        )
        offset, size = self.box(stats).split(3, dim=1)
        if prior_bounds is None:
            half_span = 0.015 + 0.97 * size.sigmoid()
            center = (1 - half_span) * offset.tanh()
        else:
            lo, hi = prior_bounds.unbind(dim=1)
            prior_half_span = (hi - lo) / 2
            half_span = (prior_half_span * (0.35 * size.tanh()).exp()).clamp(
                0.015, 0.985
            )
            center = (hi + lo) / 2 + 0.25 * prior_half_span * offset.tanh()
            center = center.clamp(half_span - 1, 1 - half_span)
        bounds = torch.stack((center - half_span, center + half_span), dim=1)
        return self.codec.decode(code * self.scale + self.center), bounds

    def lattice(self, volume, bounds, resolution):
        fields, displacements = checkpoint(
            self.mesh_head.refined_lattice,
            volume,
            resolution,
            bounds=bounds,
            input_in_bounds=True,
            use_reentrant=False,
        )
        return fields, displacements, bounds


def train(
    model, images, labels, target_bounds, points, sdf, probes, priors, args, device
):
    target_codes = []
    with torch.no_grad():
        for label in labels:
            target_codes.append(model.codec.encode(label[None].to(device).float()))
        target_codes = torch.cat(target_codes)
        model.center.copy_(target_codes.mean(dim=(0, 2, 3, 4), keepdim=True))
        model.scale.copy_(
            target_codes.std(dim=(0, 2, 3, 4), keepdim=True).clamp_min(0.1)
        )
        target_codes = (target_codes - model.center) / model.scale
    model.codec.encoder.requires_grad_(False)
    if args.freeze_codec:
        model.codec.requires_grad_(False)
    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad), lr=0.00008
    )
    generator = torch.Generator().manual_seed(71450)
    for epoch in range(1, args.epochs + 1):
        objectives = []
        for index in torch.randperm(len(images), generator=generator).tolist():
            photos = images[index].to(device)
            target = labels[index : index + 1].to(device).float()
            bounds = target_bounds[index : index + 1].to(device)
            inds = torch.randperm(points.shape[1], generator=generator)[:512]
            brackets = points[index : index + 1, inds].to(device)
            distances = sdf[index : index + 1, inds].to(device)
            xyz, truth = probes.draw(torch.tensor([index], device=device))
            counts = ((index + epoch) % 7 + 1, 8)
            optimizer.zero_grad(set_to_none=True)
            for count in counts:
                key = encode_view_prefixes(
                    model.encoder, photos, (count,), model.object_frame
                )[count]
                prior = None if priors is None else priors[index][count]
                volume, predicted_bounds = model.predict(key, prior)
                lattice = model.lattice(volume, predicted_bounds, args.resolution)
                loss = (
                    volume_loss(volume, target)
                    + args.latent_weight
                    * F.mse_loss(key, target_codes[index : index + 1])
                    + 8 * F.smooth_l1_loss(predicted_bounds, bounds, beta=0.04)
                    + 0.65
                    * uniform_probe_loss(sample_mesh_lattice(lattice, xyz), truth)
                    + 0.45 * mesh_distance_bracket_loss(lattice, brackets, distances)
                )
                (loss * 0.5).backward()
                objectives.append(loss.detach())
            optimizer.step()
        if epoch in (1, args.epochs) or epoch % 5 == 0:
            print(
                json.dumps(
                    {"epoch": epoch, "loss": float(torch.stack(objectives).mean())}
                ),
                flush=True,
            )


@torch.inference_mode()
def audit_model(model, images, entries, sources, expected, priors, arguments, device):
    rows, pending = [], deque()
    audit = json.loads(arguments.audit.read_text())
    dense, paired = audit["dense_probe_count"], audit["paired_probe_count"]
    jobs = [(index, sources[digest], dense) for index, digest in entries]
    mp = multiprocessing.get_context("spawn")
    with (
        ProcessPoolExecutor(max_workers=arguments.workers, mp_context=mp) as inputs,
        ProcessPoolExecutor(max_workers=arguments.workers, mp_context=mp) as outputs,
    ):
        for i, ((xyz, truth), job) in enumerate(
            zip(inputs.map(reference_probes, jobs), jobs, strict=True)
        ):
            name = job[1].stem
            if (
                int(truth.sum())
                != expected[name]["results"][0]["dense_mesh_occupancy"]["reference"]
            ):
                raise ValueError(f"probe geometry differs for {name}")
            codes = encode_view_prefixes(
                model.encoder, images[i].to(device), range(1, 9), model.object_frame
            )
            results = []
            for count, code in codes.items():
                prior = None if priors is None else priors[i][count]
                volume, bounds = model.predict(code, prior)
                fields, offsets = model.mesh_head.refined_lattice(
                    volume, arguments.resolution, bounds=bounds, input_in_bounds=True
                )
                vertices, faces = model.mesh_head.triangulate_lattice(
                    fields, offsets, bounds=bounds
                )[0]
                entry = {"views": count, "predicted_bounds": bounds[0].cpu().tolist()}
                results.append(entry)
                if not len(faces):
                    entry.update(
                        triangles=0,
                        watertight=False,
                        mesh_iou=None,
                        dense_mesh_iou=None,
                        paired_mesh_iou=None,
                    )
                    continue
                pending.append(
                    (
                        entry,
                        outputs.submit(
                            measure_obj,
                            vertices.cpu().numpy(),
                            faces.cpu().numpy(),
                            xyz,
                            truth,
                            paired_probe_count=paired,
                        ),
                    )
                )
                if len(pending) >= 2 * arguments.workers:
                    item, task = pending.popleft()
                    item.update(task.result())
            rows.append(
                {
                    "asset": name,
                    "prepared_view_indices": expected[name]["prepared_view_indices"],
                    "results": results,
                }
            )
            if len(rows) % 5 == 0:
                print(
                    json.dumps({"extracted": len(rows), "total": len(entries)}),
                    flush=True,
                )
        for item, task in pending:
            item.update(task.result())
    report = {
        "view_source": "fixed-training",
        "split": "train",
        "view_counts": list(range(1, 9)),
        "resolution": arguments.resolution,
        "dense_probe_count": dense,
        "paired_probe_count": paired,
        "rows": rows,
    }
    for key in ("dense_mesh", "paired_mesh"):
        report[f"{key}_joint"] = sum(
            passes_all_views(row["results"], f"{key}_iou") for row in rows
        )
        report[f"{key}_mean"] = [
            mean(row["results"][i][f"{key}_iou"] or 0 for row in rows) for i in range(8)
        ]
    write_json(arguments.output / "fixed-train-obj.json", report)


@torch.no_grad()
def baseline_boxes(state, images, device):
    encoder = image_encoder_from_checkpoint(state).to(device).eval()
    encoder.load_state_dict(state["encoder"])
    codec = codec_from_checkpoint(state).to(device).eval()
    codec.load_state_dict(state["codec"])
    center, scale = state.get("normalization") or (torch.zeros(1), torch.ones(1))
    center, scale = center.to(device), scale.to(device)
    boxes = []
    for photos in images:
        codes = encode_view_prefixes(
            encoder, photos.to(device), range(1, 9), state.get("object_frame", False)
        )
        boxes.append(
            {
                count: predicted_mesh_bounds(codec.decode(code * scale + center))
                for count, code in codes.items()
            }
        )
    return boxes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "dataset",
        "image-checkpoint",
        "codec-checkpoint",
        "object-grid",
        "brackets",
        "uniform-probes",
        "audit",
        "output",
    ):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--resolution", type=int, default=256)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--baseline-bounds", action="store_true")
    parser.add_argument("--freeze-codec", action="store_true")
    parser.add_argument("--latent-weight", type=float, default=0.10)
    args = parser.parse_args()
    if (
        args.output.exists()
        or min(args.epochs, args.workers) < 1
        or args.resolution < 16
        or not np.isfinite(args.latent_weight)
        or args.latent_weight < 0
    ):
        parser.error(
            "use a new output path, positive workers and epochs, and a valid lattice"
        )
    manifest_path = args.dataset / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    digest = file_digest(manifest_path)
    sources = {
        r["digest"]: Path(r["path"])
        for r in json.loads((args.dataset / "preparation.json").read_text())["sources"]
    }
    entries = [
        (i, r["digest"])
        for i, r in enumerate(manifest["assets"])
        if r["split"] == "train"
    ]
    expected = {r["asset"]: r for r in json.loads(args.audit.read_text())["rows"]}
    digests = [key for _, key in entries]
    image_state = torch.load(
        args.image_checkpoint, map_location="cpu", weights_only=True
    )
    codec_state = torch.load(
        args.codec_checkpoint, map_location="cpu", weights_only=True
    )
    if (
        image_state.get("fixed_training_examples") != digest
        or codec_state.get("coordinate_frame") != "object_axes"
        or codec_state.get("native_latent_side") != 16
        or set(expected) != {sources[key].stem for key in digests}
    ):
        parser.error(
            "checkpoints and audit must match the original fixed-photo training assets"
        )
    with np.load(args.object_grid, allow_pickle=False) as archive:
        if (
            archive["manifest_sha256"].item() != digest
            or archive["digests"].tolist() != digests
            or archive["grid_size"].item() != 128
        ):
            parser.error("object-axis grid must match the dataset at 128³")
        shape = (len(digests), 1, 128, 128, 128)
        labels = torch.from_numpy(
            np.unpackbits(archive["packed_occupied"], axis=1)
            .reshape(shape)
            .astype(bool)
        )
        box = torch.from_numpy(archive["world_bounds"]).float()
    with np.load(args.brackets, allow_pickle=False) as archive:
        lookup = {key: i for i, key in enumerate(archive["digests"].tolist())}
        order = [lookup[key] for key in digests]
        brackets, sdf = [
            torch.from_numpy(archive[k][order]).float() for k in ("points", "sdf")
        ]
    images = []
    for rank, (i, key) in enumerate(entries):
        selected = fixed_training_view_indices(rank, fixed_training_view_pool(manifest))
        if selected.tolist() != expected[sources[key].stem]["prepared_view_indices"]:
            parser.error(
                f"fixed-photo order differs from the audit for {sources[key].stem}"
            )
        with np.load(
            args.dataset / manifest["assets"][i]["file"], allow_pickle=False
        ) as cache:
            images.append(
                torch.stack(
                    [image_tensor(photo) for photo in cache["images"][selected]]
                )[None]
            )
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.62)
    model = ObjectAxisGeometry(image_state, codec_state).to(device)
    priors = (
        baseline_boxes(image_state, images, device) if args.baseline_bounds else None
    )
    del image_state, codec_state
    probes = UniformGeometryProbes(
        args.uniform_probes,
        manifest_path,
        [(manifest["assets"][i], "mesh") for i, _ in entries],
        8192,
        device,
    )
    args.output.mkdir()
    print(
        json.dumps(
            {
                "assets": len(entries),
                "geometry_parameters": sum(p.numel() for p in model.parameters()),
                "baseline_bounds": args.baseline_bounds,
            }
        ),
        flush=True,
    )
    train(model, images, labels, box, brackets, sdf, probes, priors, args, device)
    output_checkpoint = args.output / "model.pt"
    save_checkpoint(
        output_checkpoint,
        {
            "geometry": model.state_dict(),
            "coordinate_frame": "rgb_object_axes",
            "manifest_sha256": digest,
            "image_initialization": str(args.image_checkpoint),
            "codec_initialization": str(args.codec_checkpoint),
            "baseline_bounds": args.baseline_bounds,
        },
    )
    saved = torch.load(output_checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(saved["geometry"])
    del saved
    audit_model(model.eval(), images, entries, sources, expected, priors, args, device)


if __name__ == "__main__":
    main()
