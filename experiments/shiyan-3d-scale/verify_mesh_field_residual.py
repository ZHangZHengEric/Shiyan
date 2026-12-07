"""Recompute the paired OBJ scores for the complete spatial residual roster."""

from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np


def summarize(scores, names, closed):
    draws = np.random.default_rng(587).integers(len(scores), size=(4000, len(scores)))
    delta = scores - scores[:, :1]
    interval = np.quantile(delta[draws].mean(axis=1), (0.025, 0.975), axis=0)
    return {
        "assets": len(scores),
        "variants": {
            name: {
                "mean_iou_invalid_as_zero": float(scores[:, i].mean()),
                "passes_0_90": int((scores[:, i] >= 0.9).sum()),
                "watertight": int(closed[:, i].sum()),
                "paired_delta_from_rgb_ci95": interval[:, i].tolist(),
            }
            for i, name in enumerate(names)
        },
    }


def paired_gain(previous, current, variants):
    delta = current - previous
    draws = np.random.default_rng(587).integers(len(delta), size=(4000, len(delta)))
    intervals = np.quantile(delta[draws].mean(axis=1), (0.025, 0.975), axis=0)
    return {
        name: {
            "mean_iou_delta": float(delta[:, i].mean()),
            "paired_ci95": intervals[:, i].tolist(),
        }
        for i, name in enumerate(variants)
    }


def score_meshes(roster, baseline, experiment):
    if (
        len(roster) != 36
        or len(set(roster)) != 36
        or roster != experiment["roster"]
        or roster != [row["asset"] for row in experiment["rows"]]
        or set(roster) != {row["asset"] for row in baseline["rows"]}
        or len(baseline["rows"]) != len(roster)
    ):
        raise ValueError("both reports must cover the predefined 36 assets")
    metadata = {
        "checkpoint": "checkpoint",
        "scoring_probes": "scoring_probes",
        "selection_seed": "selection_seed",
        "export_resolution": "resolution",
        "steps": "steps",
    }
    for key, archived_key in metadata.items():
        if experiment[key] != baseline[archived_key]:
            raise ValueError(f"report differs from the archived experiment at {key}")
    archived = {row["asset"]: row for row in baseline["rows"]}
    variants = [
        "original",
        *(f"residual_{side}" for side in experiment["residual_sides"]),
    ]
    scores = np.zeros((len(roster), len(variants)))
    closed = np.zeros_like(scores, dtype=bool)
    for index, row in enumerate(experiment["rows"]):
        old = archived[row["asset"]]
        original = old["original"]["dense_mesh_occupancy"]
        if (
            not row["original"]["watertight"]
            or row["prepared_view_indices"] != old["prepared_view_indices"]
            or row["original"]["dense_mesh_occupancy"] != original
        ):
            raise ValueError(f"RGB replay differs for {row['asset']}")
        for i, name in enumerate(variants):
            mesh = row[name]
            if not mesh["watertight"]:
                continue
            counts = mesh["dense_mesh_occupancy"]
            ref, pred, shared = (
                counts[k] for k in ("reference", "predicted", "intersection")
            )
            if (
                ref != original["reference"]
                or ref <= 0
                or not 0 <= shared <= min(ref, pred)
            ):
                raise ValueError(f"invalid occupancy counts for {row['asset']} {name}")
            score = shared / (ref + pred - shared)
            if abs(score - mesh["dense_mesh_iou"]) > 1e-12:
                raise ValueError(f"IoU does not match counts for {row['asset']} {name}")
            scores[index, i] = score
            closed[index, i] = True

    return variants, scores, closed


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("roster", "residual", "archived-rgb", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--paired-fit", type=Path)
    args = parser.parse_args()
    roster = args.roster.read_text().split()
    baseline = json.loads(args.archived_rgb.read_text())
    experiment = json.loads(args.residual.read_text())
    variants, scores, closed = score_meshes(roster, baseline, experiment)
    result = {
        "checkpoint": experiment["checkpoint"],
        "selection_probes": experiment["selection_probes"],
        "fit_resolution": experiment["fit_resolution"],
        "scoring_probes": experiment["scoring_probes"],
        "reference_assisted_variants": variants[1:],
        "all": summarize(scores, variants, closed),
        "lowest_volume_quartile": summarize(scores[:24], variants, closed[:24]),
        "other_volume_quartiles": summarize(scores[24:], variants, closed[24:]),
    }
    if experiment.get("score_fields"):
        fields = {}
        for side in sorted(
            {experiment["fit_resolution"], experiment["export_resolution"]}
        ):
            values = np.array(
                [
                    [row[name]["field_scoring_iou"][str(side)] for name in variants]
                    for row in experiment["rows"]
                ]
            )
            if not np.isfinite(values).all() or np.any((values < 0) | (values > 1)):
                raise ValueError(f"invalid scoring field IoU for side {side}")
            fields[str(side)] = {
                "all_mean_iou": dict(
                    zip(variants, values.mean(axis=0).tolist(), strict=True)
                ),
                "lowest_volume_mean_iou": dict(
                    zip(variants, values[:24].mean(axis=0).tolist(), strict=True)
                ),
            }
        result["field_iou_on_obj_scoring_probes"] = fields
    if args.paired_fit is not None:
        earlier = json.loads(args.paired_fit.read_text())
        for key in (
            "selection_probes",
            "residual_sides",
            "logit_scale",
            "learning_rate",
        ):
            if earlier[key] != experiment[key]:
                raise ValueError(f"paired residual runs differ at {key}")
        _, earlier_scores, _ = score_meshes(roster, baseline, earlier)
        result["paired_previous_fit_resolution"] = earlier["fit_resolution"]
        result["paired_previous_fit"] = {
            group: paired_gain(previous, current, variants[1:])
            for group, previous, current in (
                ("all", earlier_scores[:, 1:], scores[:, 1:]),
                ("lowest_volume_quartile", earlier_scores[:24, 1:], scores[:24, 1:]),
                ("other_volume_quartiles", earlier_scores[24:, 1:], scores[24:, 1:]),
            )
        }
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
