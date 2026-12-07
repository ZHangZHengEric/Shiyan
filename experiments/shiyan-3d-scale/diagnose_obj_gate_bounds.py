"""Measure independent empty-space and missing-volume headroom in exported OBJ audits."""

import argparse
from collections import Counter
from fractions import Fraction
import json
import math
from pathlib import Path
from statistics import mean


def summarize(entries, threshold, prefix=""):
    measured = [
        item[f"{prefix}mesh_occupancy"]
        for item in entries
        if item.get("watertight") and item.get(f"{prefix}mesh_iou") is not None
    ]
    if len(measured) != len(entries) or not measured:
        raise ValueError("Expected one scored, closed OBJ per asset")

    removal_reaches = fill_reaches = passes = 0
    excess = []
    missing = []
    for item in measured:
        reference = item["reference"]
        predicted = item["predicted"]
        intersection = item["intersection"]
        if not (reference > 0 and 0 <= intersection <= min(reference, predicted)):
            raise ValueError("Invalid or empty reference occupancy")
        false_positive = predicted - intersection
        false_negative = reference - intersection
        passes += intersection / (reference + false_positive) >= threshold
        removal_reaches += intersection / reference >= threshold
        fill_reaches += reference / (reference + false_positive) >= threshold
        excess.append(false_positive / reference)
        missing.append(false_negative / reference)

    return {
        "assets": len(entries),
        "threshold": threshold,
        "passing": passes,
        "passes_if_all_false_positives_removed": removal_reaches,
        "passes_if_all_false_negatives_filled": fill_reaches,
        "false_positive_over_reference": mean(excess),
        "false_negative_over_reference": mean(missing),
    }


def diagnose(report, *, dense=False):
    if (
        report["field_only"]
        or report["lattice_only"]
        or report["view_counts"] != list(range(1, 9))
        or len(report["rows"]) != report["audited_assets"]
    ):
        raise ValueError("Expected a complete eight-view OBJ audit")
    names = {row["asset"] for row in report["rows"]}
    if len(names) != report["audited_assets"]:
        raise ValueError("Duplicate assets")

    prefix = "dense_" if dense else ""
    views = {}
    size = max(1, len(names) // 4)
    for count, threshold in ((1, 0.7), (2, 0.9), (8, 0.9)):
        entries = [row["results"][count - 1] for row in report["rows"]]
        if any(item["views"] != count for item in entries):
            raise ValueError(f"Inconsistent results for {count} views")
        overall = summarize(entries, threshold, prefix)
        ordered = sorted(
            entries, key=lambda item: item[f"{prefix}mesh_occupancy"]["reference"]
        )
        views[str(count)] = {
            **overall,
            "lowest_volume_quartile": summarize(ordered[:size], threshold, prefix),
            "highest_volume_quartile": summarize(ordered[-size:], threshold, prefix),
        }
    return {
        "checkpoint": report["geometry_checkpoint"],
        "view_source": report["view_source"],
        "split": report["split"],
        "obj_resolution": report["resolution"],
        "diagnostic_uses_reference_occupancy": True,
        "views": views,
    }


def merge_audits(reports):
    first = reports[0]
    settings = (
        "geometry_checkpoint",
        "view_source",
        "split",
        "resolution",
        "field_only",
        "lattice_only",
        "view_counts",
        "dense_probe_count",
        "uniform_probe_seed",
    )
    for report in reports:
        if any(report.get(key) != first.get(key) for key in settings):
            raise ValueError("Audit shards must share checkpoint and scoring settings")
        if len(report["rows"]) != report["audited_assets"]:
            raise ValueError("Incomplete audit shard")
    return {
        **first,
        "rows": [row for report in reports for row in report["rows"]],
        "audited_assets": sum(report["audited_assets"] for report in reports),
    }


def prefix_transitions(rows, prefix):
    curves = []
    field_curves = []
    compare_field = not prefix and all(
        "replayed_field_occupancy" in entry for row in rows for entry in row["results"]
    )
    sole_failure = Counter()
    for row in rows:
        entries = row["results"]
        if [entry["views"] for entry in entries] != list(range(1, 9)):
            raise ValueError("Expected exactly one OBJ per photo count")
        curve = []
        field_curve = []
        failures = []
        references = set()
        for entry in entries:
            counts = entry[f"{prefix}mesh_occupancy"]
            reference = counts["reference"]
            predicted = counts["predicted"]
            overlap = counts["intersection"]
            if not (
                entry["watertight"]
                and reference > 0
                and 0 <= overlap <= min(reference, predicted)
            ):
                raise ValueError("Expected scored, closed OBJs on nonempty probes")
            references.add(reference)
            extra = predicted - overlap
            iou = Fraction(overlap, reference + extra)
            passed = iou >= Fraction(7 if entry["views"] == 1 else 9, 10)
            curve.append((iou, extra, reference - overlap, passed))
            if compare_field:
                field = entry["replayed_field_occupancy"]
                field_overlap = field["intersection"]
                if field["reference"] != reference or not (
                    0 <= field_overlap <= min(reference, field["predicted"])
                ):
                    raise ValueError("Field and mesh must share valid reference probes")
                field_curve.append(
                    Fraction(
                        field_overlap, reference + field["predicted"] - field_overlap
                    )
                )
            if not passed:
                failures.append(entry["views"])
        if len(references) != 1:
            raise ValueError("View prefixes must share their reference probe counts")
        if len(failures) == 1:
            sole_failure[failures[0]] += 1
        curves.append(curve)
        if compare_field:
            field_curves.append(field_curve)

    transitions = {}
    change_threshold = Fraction(1, 50)
    for previous, current in (*zip(range(7), range(1, 8)), (0, 7)):
        pairs = [(curve[previous], curve[current]) for curve in curves]
        drops = [
            (old, new) for old, new in pairs if old[0] - new[0] >= change_threshold
        ]
        result = {
            "mean_iou_change": float(mean(new[0] - old[0] for old, new in pairs)),
            "decrease_at_least_002": len(drops),
            "increase_at_least_002": sum(
                new[0] - old[0] >= change_threshold for old, new in pairs
            ),
            "drops_with_more_false_occupancy": sum(
                new[1] > old[1] for old, new in drops
            ),
            "drops_with_more_missed_occupancy": sum(
                new[2] > old[2] for old, new in drops
            ),
            "drops_with_both_errors_increasing": sum(
                new[1] > old[1] and new[2] > old[2] for old, new in drops
            ),
            "pass_to_fail_at_each_view_gate": sum(
                old[3] and not new[3] for old, new in pairs
            ),
            "fail_to_pass_at_each_view_gate": sum(
                not old[3] and new[3] for old, new in pairs
            ),
        }
        if compare_field:
            field_drops = {
                i
                for i, curve in enumerate(field_curves)
                if curve[previous] - curve[current] >= change_threshold
            }
            mesh_drops = {
                i
                for i, (old, new) in enumerate(pairs)
                if old[0] - new[0] >= change_threshold
            }
            result["field_vs_mesh_decreases_on_same_probes"] = {
                "field": len(field_drops),
                "mesh": len(mesh_drops),
                "both": len(field_drops & mesh_drops),
            }
        transitions[f"{previous + 1}_to_{current + 1}"] = result
    return {
        "assets": len(rows),
        "sole_failing_view": {str(view): sole_failure[view] for view in range(1, 9)},
        "transitions": transitions,
    }


def joint_gate_headroom(rows, prefix):
    """Estimate how much of each occupancy error must be corrected across views."""
    if not rows:
        raise ValueError("Expected scored assets")
    cohorts = []
    oracle_passes = 0
    for row in rows:
        results = row["results"]
        if [item["views"] for item in results] != list(range(1, 9)):
            raise ValueError("Expected exactly one OBJ per photo count")
        counts = []
        scores = []
        for result in results:
            entry = result[f"{prefix}mesh_occupancy"]
            reference = entry["reference"]
            overlap = entry["intersection"]
            predicted = entry["predicted"]
            if not (
                result["watertight"]
                and reference > 0
                and 0 <= overlap <= min(reference, predicted)
            ):
                raise ValueError("Expected valid occupancy counts for a closed OBJ")
            extra = predicted - overlap
            counts.append((reference, extra, reference - overlap))
            scores.append(Fraction(overlap, reference + extra))
        if len({reference for reference, _, _ in counts}) != 1:
            raise ValueError("View prefixes must share their reference probe counts")
        # The oracle can keep using the single- or two-photo mesh for all
        # later counts. All counts after the first have the same gate.
        oracle_passes += scores[0] >= Fraction(7, 10) and max(scores[:2]) >= Fraction(
            9, 10
        )
        cohorts.append(counts)

    fractions = (0, 25, 50, 75, 100)
    gates = (7, 9, 9, 9, 9, 9, 9, 9)

    def passing_all(counts, remove_extra, fill_missing):
        return all(
            10 * (100 * reference - (100 - fill_missing) * missing)
            >= threshold * (100 * reference + (100 - remove_extra) * extra)
            for (reference, extra, missing), threshold in zip(
                counts, gates, strict=True
            )
        )

    required_correction = []
    for counts in cohorts:
        deficits = []
        for (reference, extra, missing), gate in zip(counts, gates, strict=True):
            error_mass = gate * extra + 10 * missing
            deficit = max(0, error_mass - (10 - gate) * reference)
            deficits.append(Fraction(deficit, max(1, error_mass)))
        required_correction.append(max(deficits))
    required_correction.sort()
    quantiles = {
        str(percent): float(
            100 * required_correction[math.ceil(len(rows) * percent / 100) - 1]
        )
        for percent in (25, 50, 75, 90, 95)
    }

    counts_by_correction = [
        [
            sum(passing_all(counts, remove_extra, fill_missing) for counts in cohorts)
            for fill_missing in fractions
        ]
        for remove_extra in fractions
    ]
    if counts_by_correction[-1][-1] != len(rows):
        raise ValueError("Full correction must pass every asset")
    balanced_correction_iou = {
        str(percent): [
            mean(
                (100 * reference - (100 - percent) * missing)
                / (100 * reference + (100 - percent) * extra)
                for reference, extra, missing in view_counts
            )
            for view_counts in zip(*cohorts, strict=True)
        ]
        for percent in fractions
    }
    return {
        "assets": len(rows),
        "remove_false_positive_percent_by_row": fractions,
        "fill_false_negative_percent_by_column": fractions,
        "passing_all_views_by_correction": counts_by_correction,
        "mean_iou_by_view_at_equal_correction_percent": balanced_correction_iou,
        "minimum_equal_correction_percentiles": quantiles,
        "passing_all_if_oracle_can_reuse_an_earlier_prefix": oracle_passes,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audit", type=Path, nargs="+")
    parser.add_argument("--dense", action="store_true")
    parser.add_argument("--prefix-transitions", action="store_true")
    parser.add_argument("--joint-headroom", action="store_true")
    args = parser.parse_args()
    report = merge_audits([json.loads(path.read_text()) for path in args.audit])
    result = diagnose(report, dense=args.dense)
    if args.dense:
        result["probes_per_asset"] = report["dense_probe_count"]
    if args.prefix_transitions:
        result["prefix_transitions"] = prefix_transitions(
            report["rows"], "dense_" if args.dense else ""
        )
    if args.joint_headroom:
        prefix = "dense_" if args.dense else ""
        rows = sorted(
            report["rows"],
            key=lambda row: (
                row["results"][0][f"{prefix}mesh_occupancy"]["reference"],
                row["asset"],
            ),
        )
        result["joint_headroom"] = joint_gate_headroom(rows, prefix)
        result["joint_headroom_by_reference_volume"] = [
            joint_gate_headroom(rows[start:end], prefix)
            for start, end in (
                (len(rows) * q // 4, len(rows) * (q + 1) // 4) for q in range(4)
            )
            if start < end
        ]
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
