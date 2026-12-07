"""Combine paired material measurements on the original fixed-photo assets."""

import argparse
import json
from pathlib import Path

import numpy as np


COUNTS = (1, 8)
VALID_COUNTS = tuple(range(1, 9))
COLOR = "baked_srgb_mae_255_on_matches"
COVERAGE = "matched_fraction_within_0_025"
PBR_CHANNELS = ("roughness", "metallic", "opacity", "transmission")


def paired_mae(before, after, samples):
    reduction = before - after
    return {
        "mae_before": float(before.mean()),
        "mae_after": float(after.mean()),
        "improved_assets": int((reduction > 0).sum()),
        "reduction_bootstrap_95": np.quantile(
            reduction[samples].mean(axis=1), (0.025, 0.975)
        ).tolist(),
    }


def measure_shards(
    paths, geometry, repairs=(), *, view_counts=COUNTS, allow_partial=False
):
    if (
        not view_counts
        or len(set(view_counts)) != len(view_counts)
        or any(count not in VALID_COUNTS for count in view_counts)
    ):
        raise ValueError("choose distinct input counts from one to eight")
    expected = {row["asset"]: row["prepared_view_indices"] for row in geometry["rows"]}
    if (
        geometry["split"] != "train"
        or geometry["view_source"] != "fixed-training"
        or geometry["view_counts"] != list(range(1, 9))
        or len(expected) != len(geometry["rows"])
        or any(
            len(set(indices)) != 8 or len(indices) != 8 for indices in expected.values()
        )
    ):
        raise ValueError("use a fixed-photo training geometry audit")
    rows = {view: {} for view in view_counts}
    seen = {view: set() for view in view_counts}
    pending_repairs = {view: set() for view in view_counts}
    repaired = {view: [] for view in view_counts}
    settings = {}
    inputs = [(path, False) for path in paths] + [(path, True) for path in repairs]
    for path, is_repair in inputs:
        report = json.loads(path.read_text())
        view = report["views"]
        calibration_only = "calibrations" in report
        renderer_light = "renderer_light_calibration" in report
        variants = tuple(
            report["calibrations"] if calibration_only else report["variant_names"]
        )
        appearances = (
            [report["appearance"]]
            if calibration_only or renderer_light
            else report["appearance_variants"]
        )
        key = (
            report["manifest_sha256"],
            tuple(Path(value).resolve() for value in appearances),
            calibration_only,
            report["texture_size"],
            report["mesh_extraction"],
            report.get("atlas_face_group_size"),
            report.get("reference_pbr", False),
            renderer_light,
        )
        calibrations = tuple(
            Path(value).resolve() for value in report.get("appearance_calibrations", ())
        )
        if renderer_light:
            calibrations = (Path(report["renderer_light_calibration"]).resolve(),)
        if (
            view not in rows
            or report["split"] != "train"
            or report["view_source"] != "fixed-training"
            or Path(report["geometry"]).resolve()
            != Path(geometry["geometry_checkpoint"]).resolve()
            or report["resolution"] != geometry["resolution"]
            or not (
                report["mesh_extraction"] == "refined-marching-cubes"
                or (
                    report["mesh_extraction"] == "checkpoint"
                    and geometry.get("mesh_extraction") == "learned-tetrahedra"
                )
            )
            or report["split_assets"] != len(expected)
            or report["assets"] != len(report["rows"])
            or report["scored"] != sum("scores" in row for row in report["rows"])
            or bool(report.get("marching_field_shift")) != is_repair
            or settings.setdefault("common", key) != key
            or settings.setdefault(view, (variants, calibrations))
            != (variants, calibrations)
            or (
                not calibration_only
                and settings.setdefault("appearance_variants", variants) != variants
            )
            or len(variants) != 2
            or len(set(variants)) != 2
        ):
            raise ValueError(f"incompatible or incomplete color shard: {path}")
        for row in report["rows"]:
            name = row["asset"].rsplit("-", 1)[0]
            if (
                name not in expected
                or row["prepared_view_indices"] != expected[name][:view]
                or (is_repair and name not in pending_repairs[view])
                or (not is_repair and name in seen[view])
            ):
                raise ValueError(f"unexpected asset or photo pair in {path}: {name}")
            seen[view].add(name)
            if not is_repair and "error" in row:
                pending_repairs[view].add(name)
                continue
            if len(row.get("scores", ())) != 2:
                raise ValueError(f"missing paired material scores in {path}: {name}")
            before, after = row["scores"]
            values = [before[COLOR], after[COLOR], before[COVERAGE]]
            if (
                before[COVERAGE] != after[COVERAGE]
                or any(value is None for value in values)
                or not np.isfinite(values).all()
            ):
                raise ValueError(
                    f"material comparison must cover the same surface: {name}"
                )
            for variant in variants:
                artifact = path.parent / variant / f"{row['asset']}.glb"
                with artifact.open("rb") as source:
                    if source.read(4) != b"glTF":
                        raise ValueError(f"invalid GLB: {artifact}")
            rows[view][name] = (before, after)
            if is_repair:
                pending_repairs[view].remove(name)
                repaired[view].append(name)

    results = {}
    for view in view_counts:
        if not allow_partial and rows[view].keys() != expected.keys():
            raise ValueError(
                f"{view} views: measured {len(rows[view])} of {len(expected)} assets; "
                f"repair required for {sorted(pending_repairs[view])}"
            )
        pairs = [rows[view][name] for name in expected if name in rows[view]]
        if not pairs:
            results[view] = {"assets": 0, "expected_assets": len(expected)}
            continue
        rng = np.random.default_rng(430 + view)
        samples = rng.integers(len(pairs), size=(10000, len(pairs)))
        color = paired_mae(
            *np.array([(a[COLOR], b[COLOR]) for a, b in pairs]).T, samples
        )
        results[view] = {
            "assets": len(pairs),
            "sRGB_mae_before": color["mae_before"],
            "sRGB_mae_after": color["mae_after"],
            "mean_matched_surface_coverage": float(
                np.mean([a[COVERAGE] for a, _ in pairs])
            ),
            "improved_assets": color["improved_assets"],
            "repaired_assets": repaired[view],
            "reduction_bootstrap_95": color["reduction_bootstrap_95"],
        }
        if allow_partial:
            results[view]["expected_assets"] = len(expected)
            results[view]["pending_repairs"] = sorted(pending_repairs[view])
        material = {}
        for channel in PBR_CHANNELS:
            key = f"baked_{channel}_mae_on_matches"
            if not any(key in a or key in b for a, b in pairs):
                continue
            values = np.asarray(
                [(a.get(key), b.get(key)) for a, b in pairs], dtype=float
            )
            if not np.isfinite(values).all():
                raise ValueError(f"{view} views: missing paired {channel} errors")
            material[channel] = paired_mae(*values.T, samples)
        if material:
            results[view]["pbr"] = material
    if settings.get("common", (None, None, False))[2]:
        return {
            "variants_by_view": {
                view: settings[view][0] for view in view_counts if view in settings
            },
            "views": results,
        }
    return {"variants": settings.get("appearance_variants", ()), "views": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geometry-audit", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--repair", type=Path, action="append", default=[])
    parser.add_argument(
        "--views", type=int, choices=VALID_COUNTS, nargs="+", default=COUNTS
    )
    parser.add_argument("--allow-partial", action="store_true")
    parser.add_argument("shards", type=Path, nargs="+")
    args = parser.parse_args()
    geometry = json.loads(args.geometry_audit.read_text())
    result = (
        json.dumps(
            measure_shards(
                args.shards,
                geometry,
                args.repair,
                view_counts=args.views,
                allow_partial=args.allow_partial,
            ),
            indent=2,
        )
        + "\n"
    )
    if args.output is not None:
        with args.output.open("x") as output:
            output.write(result)
    print(result, end="")


if __name__ == "__main__":
    main()
