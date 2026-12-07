"""Compare reference color, continuous material and GLB readback on the same surface samples."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from evaluate import baked_surface_samples, reference
from material_surface_queries import project_surface_samples
from reconstruct_with_codec import CodecReconstruction
from shiyan.three_d.assets import linear_to_srgb
from shiyan.three_d.data import file_digest, image_tensor, write_json
from shiyan.three_d.export import sample_material
from shiyan.three_d.model import text_tokens


def color_error(predicted, expected):
    return float(
        255 * np.abs(linear_to_srgb(predicted) - linear_to_srgb(expected)).mean()
    )


def surface_color_errors(field, baked, expected, distances):
    matched = distances <= 0.025
    if not matched.any():
        return {
            "coverage": 0.0,
            "field_srgb_mae": None,
            "glb_srgb_mae": None,
            "bake_to_field_srgb_mae": None,
        }
    return {
        "coverage": float(matched.mean()),
        "field_srgb_mae": color_error(field[matched], expected[matched]),
        "glb_srgb_mae": color_error(baked[matched], expected[matched]),
        "bake_to_field_srgb_mae": color_error(baked[matched], field[matched]),
    }


def registration_errors(model, field, surface, exact, distances, predicted):
    points = torch.as_tensor(surface, device=field.device)[None]
    projected, supported = project_surface_samples(field.volume, points)
    supported = supported[0].cpu().numpy()
    registered = distances <= 0.025
    common = supported & registered
    projected = projected[0].cpu().numpy()
    prior = (
        sample_material(model, field, projected[common], 8192)[:, :3]
        if common.any()
        else None
    )
    return {
        "projection_coverage": float(supported.mean()),
        "matched_recall": float(common.sum() / registered.sum())
        if registered.any()
        else None,
        "projection_only_fraction": float((supported & ~registered).mean()),
        "common_position_gap": float(
            np.linalg.norm(projected[common] - exact[common], axis=-1).mean()
        )
        if common.any()
        else None,
        "registration_color_difference_srgb_255": color_error(prior, predicted[common])
        if prior is not None
        else None,
    }


def reference_with_pair(task):
    job, paths = task
    values = reference(job)
    return values, baked_surface_samples(paths, values[3])


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--geometry-codec", type=Path, required=True)
    parser.add_argument(
        "--variant",
        action="append",
        nargs=4,
        required=True,
        metavar=("NAME", "APPEARANCE", "CALIBRATION", "BAKES"),
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--paired-bakes", action="store_true")
    parser.add_argument("--surface-registration", action="store_true")
    args = parser.parse_args()
    names = [name for name, *_ in args.variant]
    if len(set(names)) != len(names) or args.workers < 1 or args.output.exists():
        parser.error("use distinct variants, a new output, and a positive worker count")
    directories = [Path(folder) for _, _, _, folder in args.variant]
    if args.paired_bakes:
        reports = [
            json.loads((folder.parent / "metrics.json").read_text())
            for folder in directories
        ]
        count = reports[0]["views"]
        assets = {row["asset"] for row in reports[0]["rows"] if "scores" in row}
        for folder, report, (_, appearance, calibration, _) in zip(
            directories, reports, args.variant, strict=True
        ):
            if folder.name not in report.get("variant_names", ()) or (
                report["views"] != count
                or report["render_views"] != 8
                or report["render_order"]
                != np.random.default_rng(114).permutation(8)[:count].tolist()
                or Path(report["geometry"]) != args.geometry_codec
                or {row["asset"] for row in report["rows"] if "scores" in row} != assets
            ):
                parser.error(
                    "use variants paired on the same held-out assets and geometry"
                )
            index = report["variant_names"].index(folder.name)
            calibrations = report.get("appearance_calibrations")
            expected = Path(calibrations[index]) if calibrations else None
            if Path(report["appearance_variants"][index]) != Path(
                appearance
            ) or expected != (None if calibration == "none" else Path(calibration)):
                parser.error(
                    "use the appearance and calibration saved in the paired bake report"
                )
    else:
        samples = [
            json.loads((folder / "baked-appearance-sample.json").read_text())
            for folder in directories
        ]
        first = samples[0]
        assets = {row["asset"] for row in first["assets"] if row["split"] == "val"}
        count = first["views"]
        for folder, sample, (_, appearance, calibration, _) in zip(
            directories, samples, args.variant, strict=True
        ):
            metrics = json.loads((folder / "metrics.json").read_text())
            calibration_name = None if calibration == "none" else Path(calibration).name
            if (
                sample["views"] != count
                or {row["asset"] for row in sample["assets"] if row["split"] == "val"}
                != assets
                or metrics["view_source"] != "held-out"
                or metrics.get("project_colors")
                or metrics.get("geometry_calibration")
                or metrics.get("held_out_elevation_degrees") is not None
                or Path(metrics["geometry_checkpoint_path"]) != args.geometry_codec
                or Path(metrics["appearance_checkpoint"]) != Path(appearance)
                or metrics.get("color_calibration") != calibration_name
                or max(item["views"] for item in metrics["summary"]) != 8
            ):
                parser.error(
                    "use the baked variants' actual checkpoints, identical uncalibrated geometry and the standard eight-view pool"
                )
    manifest_path = args.dataset / "manifest.json"
    if args.paired_bakes and any(
        report.get("manifest_sha256") != file_digest(manifest_path)
        for report in reports
    ):
        parser.error("the paired bake report must match the dataset")
    manifest = json.loads(manifest_path.read_text())
    sources = {
        row["digest"]: Path(row["path"])
        for row in json.loads((args.dataset / "preparation.json").read_text())[
            "sources"
        ]
    }
    settings = (
        manifest["image_size"],
        8,
        manifest.get("render_min_size", manifest["image_size"]),
        manifest.get("vary_camera", False),
        manifest.get("vary_aspect", False),
    )
    labels = {}
    jobs = []
    for index, row in enumerate(manifest["assets"]):
        digest = row["digest"]
        source = sources[digest]
        name = f"{source.stem}-{digest[:8]}" if args.paired_bakes else source.stem
        if row["split"] == "val" and name in assets:
            labels[source] = name
            jobs.append((source, 28104 + index, [38624, int(digest[:8], 16)], settings))
    if not jobs or len(jobs) != len(assets):
        parser.error("baked samples must map uniquely to the dataset validation assets")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.22)
    models = [
        CodecReconstruction(
            args.geometry_codec,
            Path(appearance),
            None if calibration == "none" else Path(calibration),
        )
        .to(device)
        .eval()
        for _, appearance, calibration, _ in args.variant
    ]
    order = np.random.default_rng(114).permutation(8)[:count]
    present = torch.ones(1, count, dtype=torch.bool, device=device)
    absent = torch.zeros(1, dtype=torch.bool, device=device)
    rows = []
    with ProcessPoolExecutor(
        max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        if args.paired_bakes:
            paired_tasks = [
                (job, tuple(root / f"{labels[job[0]]}.glb" for root in directories))
                for job in jobs
            ]
            references = pool.map(reference_with_pair, paired_tasks)
        else:
            references = ((values, None) for values in pool.map(reference, jobs))
        for job, (ref, paired) in zip(jobs, references, strict=True):
            _, _, _, surface, expected, rendered = ref
            name = job[0].stem
            rgb, *_ = rendered
            images = torch.stack([image_tensor(rgb[i]) for i in order])[None].to(device)
            values = {}
            for index, (label, model, root) in enumerate(
                zip(names, models, directories, strict=True)
            ):
                if paired is not None:
                    baked, distances, closest = paired
                    observed = baked[index]
                else:
                    (observed,), distances, closest = baked_surface_samples(
                        (root / f"val-{name}-pbr.glb",), surface
                    )
                tokens = text_tokens("", model.config.text_bytes)[None].to(device)
                field = model.encode(images, present, tokens, absent)
                predicted = sample_material(model, field, closest, 8192)[:, :3]
                values[label] = surface_color_errors(
                    predicted, observed, expected, distances
                )
                if args.surface_registration:
                    values[label].update(
                        registration_errors(
                            model, field, surface, closest, distances, predicted
                        )
                    )
            rows.append({"asset": name, "results": values})
            print(json.dumps({"evaluated": len(rows), "total": len(jobs)}), flush=True)
    summary = {}
    for name in names:
        values = [row["results"][name] for row in rows]
        summary[name] = {}
        for key in values[0]:
            data = [row[key] for row in values if row[key] is not None]
            summary[name][key] = mean(data) if data else None
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, {"views": count, "summary": summary, "assets": rows})
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
