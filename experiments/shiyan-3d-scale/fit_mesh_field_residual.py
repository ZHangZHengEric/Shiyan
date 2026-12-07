"""Measure how much geometry a reference-fitted spatial residual can recover."""

from argparse import ArgumentParser
from functools import partial
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from audit_exported_geometry import contains_in_batches, input_and_truth, measure_obj
from evaluate import reference_uniform_points
from fit_mesh_latents import fit_latent
from grid_boundary_supervision import GridBoundaryTargets
from native_codec import decode_geometry
from shape_codec import (
    codec_from_checkpoint,
    encode_view_prefixes,
    fixed_training_view_indices,
    fixed_training_view_pool,
    image_encoder_from_checkpoint,
    refine_training_lattice,
    sample_mesh_lattice,
)
from shiyan.three_d.assets import Asset
from shiyan.three_d.data import file_digest, image_tensor, write_json
from shiyan.three_d.mesh_head import mesh_head_from_checkpoint
from uniform_geometry_probes import UniformGeometryProbes


FIT_RESOLUTION = 128
EXPORT_RESOLUTION = 256
SELECTION_PROBES = 16384
SCORING_PROBES = 65536
LOGIT_SCALE = 20.0
LEARNING_RATE = 0.025
SELECTION_SEED = 4927738


def corrected_lattice(lattice, residual):
    fields, offsets = lattice
    correction = F.interpolate(
        residual[:, None],
        size=fields.shape[-3:],
        mode="trilinear",
        align_corners=True,
    )[:, 0]
    return fields + LOGIT_SCALE * correction, offsets


def score_field(lattice, points, truth):
    xyz = torch.as_tensor(points, device=lattice[0].device)[None]
    expected = torch.as_tensor(truth, device=xyz.device)[None]
    predicted = sample_mesh_lattice(lattice, xyz) > 0
    return (
        (predicted & expected).sum() / (predicted | expected).sum().clamp_min(1)
    ).item()


def main():
    parser = ArgumentParser(description=__doc__)
    for name in (
        "dataset",
        "checkpoint",
        "uniform-probes",
        "boundary-targets",
        "roster",
        "output",
    ):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=160)
    parser.add_argument("--selection-probes", type=int, default=SELECTION_PROBES)
    parser.add_argument("--score-fields", action="store_true")
    parser.add_argument(
        "--fit-resolution",
        type=int,
        choices=(FIT_RESOLUTION, EXPORT_RESOLUTION),
        default=FIT_RESOLUTION,
    )
    parser.add_argument("--sides", type=int, nargs="+", default=[32, 64])
    parser.add_argument("--gpu-memory-fraction", type=float, default=0.18)
    args = parser.parse_args()
    names = args.roster.read_text().split()
    if not names or len(set(names)) != len(names) or args.output.exists():
        parser.error("provide a distinct roster and a fresh output path")
    if args.steps < 1 or not all(2 <= side <= FIT_RESOLUTION for side in args.sides):
        parser.error(
            "provide positive steps and residual sides within the fitting lattice"
        )
    if args.selection_probes < SELECTION_PROBES:
        parser.error("provide at least 16,384 independent selection points")
    if len(set(args.sides)) != len(args.sides):
        parser.error("each residual side must be unique")
    torch.cuda.set_per_process_memory_fraction(args.gpu_memory_fraction)
    device = torch.device("cuda")
    manifest_path = args.dataset / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    sources = {
        row["digest"]: Path(row["path"])
        for row in json.loads((args.dataset / "preparation.json").read_text())[
            "sources"
        ]
    }
    train = [
        (i, row) for i, row in enumerate(manifest["assets"]) if row["split"] == "train"
    ]
    selected = {}
    for position, (manifest_index, row) in enumerate(train):
        source = sources[row["digest"]]
        if source.stem in names:
            if source.stem in selected:
                parser.error(f"ambiguous asset {source.stem}")
            selected[source.stem] = position, manifest_index, row, source
    if set(names) != selected.keys():
        parser.error(f"missing training assets: {sorted(set(names) - selected.keys())}")

    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if state.get("fixed_training_examples") != file_digest(manifest_path):
        parser.error("checkpoint and fixed photos must share the same manifest")
    if state.get("mesh_compact_bounds", False):
        parser.error("this experiment requires a fixed world-space lattice")
    head = mesh_head_from_checkpoint(state)
    if head is None:
        parser.error("checkpoint must include a learned mesh head")
    codec = codec_from_checkpoint(state)
    codec.load_state_dict(state["codec"])
    encoder = image_encoder_from_checkpoint(state)
    encoder.load_state_dict(state["encoder"])
    for model in (codec, encoder, head):
        model.to(device).eval().requires_grad_(False)
    center, scale = state.get("normalization") or (torch.zeros(1), torch.ones(1))
    center, scale = center.to(device), scale.to(device)

    probes = UniformGeometryProbes(
        args.uniform_probes,
        manifest_path,
        [(row, "image") for _, row in train],
        8192,
        device,
        reserve=0,
        stratify=True,
    )
    targets = GridBoundaryTargets(
        args.boundary_targets,
        manifest_path,
        [row["digest"] for _, row in train],
        EXPORT_RESOLUTION,
        device,
    )
    view_pool = fixed_training_view_pool(manifest)
    report = {
        "checkpoint": str(args.checkpoint),
        "manifest_sha256": file_digest(manifest_path),
        "roster": names,
        "steps": args.steps,
        "fit_resolution": args.fit_resolution,
        "export_resolution": EXPORT_RESOLUTION,
        "residual_sides": args.sides,
        "logit_scale": LOGIT_SCALE,
        "learning_rate": LEARNING_RATE,
        "selection_probes": args.selection_probes,
        "score_fields": args.score_fields,
        "selection_seed": SELECTION_SEED,
        "scoring_probes": SCORING_PROBES,
        "rows": [],
    }
    for name in names:
        position, manifest_index, row, source = selected[name]
        photo_ids = fixed_training_view_indices(position, view_pool)[:8]
        photos, points, truth, _ = input_and_truth(
            (
                manifest_index,
                row["digest"],
                source,
                None,
                {},
                False,
                SCORING_PROBES,
                (args.dataset / row["file"], photo_ids, False),
            )
        )
        with torch.no_grad():
            images = torch.stack([image_tensor(photo) for photo in photos])[None].to(
                device
            )
            latent = encode_view_prefixes(
                encoder, images, (8,), state.get("object_frame", False)
            )[8]
            volume, detail = decode_geometry(codec, latent * scale + center)
            base = refine_training_lattice(
                head, volume, args.fit_resolution, detail=detail
            )

        positions = reference_uniform_points(
            np.random.default_rng([SELECTION_SEED, manifest_index]),
            args.selection_probes,
        )
        selection = (
            torch.from_numpy(positions)[None].to(device),
            torch.from_numpy(contains_in_batches(Asset(source).solid, positions))[
                None
            ].to(device),
        )
        index = torch.tensor([position], device=device)
        result = {"asset": name, "prepared_view_indices": photo_ids.tolist()}
        residuals = {}
        for side in args.sides:
            probes.stratified_generator.manual_seed(46077 + position)
            initial = volume.new_zeros(1, side, side, side)
            residual, before, after, trace = fit_latent(
                initial,
                partial(corrected_lattice, base),
                targets,
                probes,
                index,
                selection,
                args.steps,
                LEARNING_RATE,
            )
            variant = f"residual_{side}"
            result[variant] = {"selection_iou": [before, after], "trace": trace}
            residuals[variant] = residual
        with torch.no_grad():
            exported = base
            if args.fit_resolution != EXPORT_RESOLUTION:
                exported = refine_training_lattice(
                    head, volume, EXPORT_RESOLUTION, detail=detail
                )
            field_resolutions = {args.fit_resolution: base, EXPORT_RESOLUTION: exported}
            for variant, residual in {"original": None, **residuals}.items():
                if args.score_fields:
                    result.setdefault(variant, {})["field_scoring_iou"] = {
                        str(side): score_field(
                            lattice
                            if residual is None
                            else corrected_lattice(lattice, residual),
                            points,
                            truth,
                        )
                        for side, lattice in field_resolutions.items()
                    }
                field = (
                    exported
                    if residual is None
                    else corrected_lattice(exported, residual)
                )
                ((vertices, faces),) = head.triangulate_lattice(*field)
                result.setdefault(variant, {}).update(
                    measure_obj(
                        vertices.cpu().numpy(), faces.cpu().numpy(), points, truth
                    )
                )
                del field, vertices, faces
        del base, exported
        report["rows"].append(result)
        temporary = args.output.with_suffix(".tmp")
        write_json(temporary, report)
        temporary.replace(args.output)
        print(
            json.dumps(
                {
                    "asset": name,
                    **{
                        variant: result[variant]["dense_mesh_iou"]
                        for variant in ("original", *residuals)
                    },
                }
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
