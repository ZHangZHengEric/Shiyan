"""Estimate color-only correction headroom on actual matched GLB samples."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from statistics import mean

import numpy as np

from evaluate import baked_surface_samples, reference_material_surface
from shiyan.three_d.assets import Asset, linear_to_srgb
from shiyan.three_d.data import write_json


def affine_fit(rgb, reference):
    x = np.column_stack((rgb, np.ones(len(rgb))))
    identity = np.vstack((np.eye(3), np.zeros((1, 3))))
    regularizer = np.diag([0.002, 0.002, 0.002, 0.0002]) * len(rgb)
    coefficients = identity.copy()
    for _ in range(8):
        residual = x @ coefficients - reference
        for channel in range(3):
            weight = 1 / np.maximum(np.abs(residual[:, channel]), 0.012)
            weighted = x.T * weight
            coefficients[:, channel] = np.linalg.solve(
                weighted @ x + regularizer,
                weighted @ reference[:, channel] + regularizer @ identity[:, channel],
            )
    return coefficients


def measure(job):
    index, source, exported = job
    reference = Asset(source)
    surface, truth = reference_material_surface(reference, 28104 + index)
    samples, distance, _ = baked_surface_samples(
        [exported], surface.astype(np.float32), all_material_channels=True
    )
    matched = distance <= 0.025
    if matched.sum() < 32:
        raise ValueError(f"too few matched color samples for {source.stem}")
    observed = linear_to_srgb(samples[0][matched, :3])
    expected = linear_to_srgb(truth[matched, :3])
    order = np.random.default_rng(137 + index).permutation(len(observed))
    outcomes = {"baseline": [], "offset": [], "affine": []}
    for fold in (0, 1):
        fit = order[fold::2]
        score = order[1 - fold :: 2]
        rgb = observed[score]
        offset = np.median(expected[fit] - observed[fit], axis=0)
        matrix = affine_fit(observed[fit], expected[fit])
        corrected = np.column_stack((rgb, np.ones(len(rgb)))) @ matrix
        for name, candidate in (
            ("baseline", rgb),
            ("offset", rgb + offset),
            ("affine", corrected),
        ):
            outcomes[name].extend(
                np.abs(candidate.clip(0, 1) - expected[score]).mean(axis=1) * 255
            )
    return {
        "asset": source.stem,
        "matched": int(matched.sum()),
        "total": len(matched),
        "srgb_mae": {name: float(np.mean(errors)) for name, errors in outcomes.items()},
    }


def bake_jobs(dataset, bakes, *, split):
    manifest = json.loads((dataset / "manifest.json").read_text())
    sources = {
        row["digest"]: Path(row["path"])
        for row in json.loads((dataset / "preparation.json").read_text())["sources"]
    }
    jobs = []
    for index, row in enumerate(manifest["assets"]):
        if row["split"] != split:
            continue
        digest = row["digest"]
        source = sources[digest]
        exported = bakes / f"{source.stem}-{digest[:8]}.glb"
        if not exported.is_file():
            raise FileNotFoundError(exported)
        jobs.append((index, source, exported))
    return jobs


def dev_bake_jobs(dataset, bakes):
    return bake_jobs(dataset, bakes, split="val")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--bakes", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    jobs = dev_bake_jobs(args.dataset, args.bakes)
    if not jobs or args.output.exists() or args.workers < 1:
        p.error("use a complete held-out cohort, positive workers and a new report")
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(measure, jobs))
    summary = {
        key: mean(row["srgb_mae"][key] for row in rows) for key in rows[0]["srgb_mae"]
    }
    result = {
        "assets": len(jobs),
        "reference_assisted": True,
        "score_pixel_fold_reused_for_fit": False,
        "matched_reference_fraction": mean(
            row["matched"] / row["total"] for row in rows
        ),
        "srgb_mae": summary,
        "rows": rows,
    }
    write_json(args.output, result)
    print(
        json.dumps(
            {key: value for key, value in result.items() if key != "rows"}, indent=2
        )
    )


if __name__ == "__main__":
    main()
