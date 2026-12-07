"""Verify a complete fixed-photo OBJ audit against its frozen training roster."""

import argparse
import json
from pathlib import Path
from statistics import mean

VIEW_COUNTS = list(range(1, 9))
PROBE_COUNT = 65536


def verify(
    fixed_report, shard_reports, asset_roster=None, *, allow_one_field_difference=False
):
    if (
        not fixed_report["field_only"]
        or fixed_report["view_source"] != "fixed-training"
        or fixed_report["split"] != "train"
        or fixed_report["view_counts"] != VIEW_COUNTS
    ):
        raise ValueError("Expected a fixed-photo training field report")
    expected = {row["asset"]: row for row in fixed_report["rows"]}
    if (
        len(expected) != len(fixed_report["rows"])
        or len(expected) != fixed_report["split_assets"]
    ):
        raise ValueError("Training roster is incomplete or contains duplicates")

    training_assets = len(expected)
    if asset_roster is not None:
        requested = set(asset_roster)
        if (
            not requested
            or len(requested) != len(asset_roster)
            or not requested <= expected.keys()
        ):
            raise ValueError("Expected a nonempty list of distinct training assets")
        expected = {asset: expected[asset] for asset in requested}

    scores = {}
    closed = 0
    replay_differences = []
    for report in shard_reports:
        if (
            report["field_only"]
            or report["lattice_only"]
            or report["view_source"] != "fixed-training"
            or report["split"] != "train"
            or report["view_counts"] != VIEW_COUNTS
            or report["geometry_checkpoint"] != fixed_report["geometry_checkpoint"]
            or report["uniform_probe_seed"] != fixed_report["uniform_probe_seed"]
            or report["split_assets"] != training_assets
            or report["resolution"] != 256
            or report["dense_probe_count"] != PROBE_COUNT
        ):
            raise ValueError("Incompatible shard settings")
        names = [row["asset"] for row in report["rows"]]
        if len(names) != len(set(names)) or sorted(names) != report["requested_assets"]:
            raise ValueError("Shard contains missing or duplicate assets")
        for row in report["rows"]:
            asset = row["asset"]
            if asset in scores or asset not in expected:
                raise ValueError(
                    f"Duplicate or unexpected asset across shards: {asset}"
                )
            source = expected[asset]
            if row["prepared_view_indices"] != source["prepared_view_indices"]:
                raise ValueError(f"Prepared photos differ for {asset}")
            results = row["results"]
            if [item["views"] for item in results] != VIEW_COUNTS:
                raise ValueError(f"Incorrect view counts for {asset}")
            asset_scores = []
            for item, field in zip(results, source["results"], strict=True):
                observed = item["replayed_field_occupancy"]
                expected_field = field["replayed_field_occupancy"]
                if observed != expected_field:
                    # These count changes must be consistent with one predicted sign
                    # flip. The independently scored OBJ and reference stay fixed.
                    predicted_delta = (
                        observed["predicted"] - expected_field["predicted"]
                    )
                    intersection_delta = (
                        observed["intersection"] - expected_field["intersection"]
                    )
                    if not (
                        allow_one_field_difference
                        and observed["reference"] == expected_field["reference"]
                        and abs(predicted_delta) == 1
                        and intersection_delta in (0, predicted_delta)
                        and 0
                        <= observed["intersection"]
                        <= min(observed["predicted"], observed["reference"])
                    ):
                        raise ValueError(
                            f"Checkpoint replay differs for {asset}, view {item['views']}"
                        )
                    replay_differences.append(
                        {
                            "asset": asset,
                            "views": item["views"],
                            "predicted_probe_delta": predicted_delta,
                            "intersection_probe_delta": intersection_delta,
                        }
                    )
                if item["watertight"] and item["triangles"] > 0:
                    closed += 1
                    asset_scores.append(item["dense_mesh_iou"])
                else:
                    asset_scores.append(None)
            scores[asset] = asset_scores

    if scores.keys() != expected.keys():
        raise ValueError(
            f"Missing {len(expected.keys() - scores.keys())} training assets"
        )

    def passes(score, count):
        return score is not None and score >= (0.7 if count == 1 else 0.9)

    summary = {
        "checkpoint": fixed_report["geometry_checkpoint"],
        "resolution": 256,
        "probes_per_asset": PROBE_COUNT,
        "training_assets": training_assets,
        "assets": len(scores),
        "closed_objs": closed,
        "expected_objs": len(scores) * len(VIEW_COUNTS),
        "passing_all": sum(
            all(
                passes(score, count)
                for count, score in zip(VIEW_COUNTS, values, strict=True)
            )
            for values in scores.values()
        ),
        "views": {
            str(count): {
                "passing": sum(
                    passes(values[index], count) for values in scores.values()
                ),
                "mean_iou_invalid_as_zero": mean(
                    values[index] or 0 for values in scores.values()
                ),
            }
            for index, count in enumerate(VIEW_COUNTS)
        },
        "scores_per_asset": scores,
    }
    if allow_one_field_difference:
        summary["field_replay_differences"] = replay_differences
    missing = training_assets - len(scores)
    if missing:
        summary["unaudited_assets"] = missing
        summary["full_training_passing_all_bounds"] = [
            summary["passing_all"],
            summary["passing_all"] + missing,
        ]
        for view in summary["views"].values():
            audited_iou_sum = view["mean_iou_invalid_as_zero"] * len(scores)
            view["full_training_mean_iou_bounds"] = [
                audited_iou_sum / training_assets,
                (audited_iou_sum + missing) / training_assets,
            ]
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixed_report", type=Path)
    parser.add_argument("shards", type=Path, nargs="+")
    parser.add_argument("--asset-roster", type=Path, help="Verify a named subset")
    args = parser.parse_args()
    fixed_report = json.loads(args.fixed_report.read_text())
    shards = (json.loads(path.read_text()) for path in args.shards)
    roster = args.asset_roster.read_text().splitlines() if args.asset_roster else None
    print(json.dumps(verify(fixed_report, shards, roster), indent=2))


if __name__ == "__main__":
    main()
