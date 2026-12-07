"""Compare decoder and deformed-lattice scores against the matching exported OBJ."""

import argparse
import json
from pathlib import Path
from statistics import mean


MATCHED_SETTINGS = (
    "geometry_checkpoint",
    "view_source",
    "source_report",
    "view_counts",
    "split",
    "resolution",
    "mesh_coarse_displacement",
    "mesh_compact_bounds",
    "uniform_probe_seed",
    "dense_probe_count",
    "paired_probe_count",
    "mesh_refinement_resolution",
)
MODES = ("decoder", "lattice")


def passes(iou, views):
    return iou is not None and iou >= (0.7 if views == 1 else 0.9)


def disagreement(entries, mode):
    selected = [
        row for row in entries if row["mesh_iou"] is not None and row[mode] is not None
    ]
    error = [abs(row[mode] - row["mesh_iou"]) for row in selected]
    return {
        "scored": len(selected),
        "mean_absolute_iou_difference": mean(error) if error else None,
        "maximum_absolute_iou_difference": max(error, default=None),
        "same_probe_counts": sum(row[f"{mode}_counts_equal"] for row in selected),
        "false_passes": sum(
            passes(row[mode], row["views"])
            and not passes(row["mesh_iou"], row["views"])
            for row in entries
        ),
        "missed_passes": sum(
            not passes(row[mode], row["views"])
            and passes(row["mesh_iou"], row["views"])
            for row in entries
        ),
    }


def compare(lattice_path, obj_path):
    lattice = json.loads(lattice_path.read_text())
    mesh = json.loads(obj_path.read_text())
    if not lattice["lattice_only"] or mesh.get("lattice_only") or mesh["field_only"]:
        raise ValueError(
            "the first input must be a lattice report and the second an OBJ report"
        )
    if mesh["mesh_extraction"] != "learned-tetrahedra":
        raise ValueError("require actual OBJ from the matching learned tetrahedra")
    if lattice.get("dense_probe_count") is not None:
        raise ValueError(
            "the lattice and OBJ statistics must use standard uniform probes"
        )
    for field in MATCHED_SETTINGS:
        if lattice.get(field) != mesh.get(field):
            raise ValueError(f"reports differ at {field}")
    lattice_assets, mesh_assets = [
        {row["asset"]: row for row in report["rows"]} for report in (lattice, mesh)
    ]
    if (
        lattice_assets.keys() != mesh_assets.keys()
        or len(lattice_assets) != lattice["audited_assets"]
        or len(mesh_assets) != mesh["audited_assets"]
    ):
        raise ValueError("reports must cover the same assets without duplicates")
    view_counts = lattice["view_counts"]
    rows = {}
    for name, left in lattice_assets.items():
        right = mesh_assets[name]
        if left.get("prepared_view_indices") != right.get("prepared_view_indices"):
            raise ValueError(f"reports have different photos for {name}")
        entries = []
        for v, a, b in zip(view_counts, left["results"], right["results"], strict=True):
            if a["views"] != v or b["views"] != v:
                raise ValueError(f"incorrect view ordering for {name}")
            decoder = a["replayed_field_occupancy"]
            refined = a["lattice_score"]["occupancy"]
            actual = b.get("mesh_occupancy")
            if b["mesh_iou"] is not None and (actual is None or not b["watertight"]):
                raise ValueError(f"inconsistent OBJ measurement for {name}, {v} views")
            references = [
                decoder["reference"],
                refined["reference"],
                b["replayed_field_occupancy"]["reference"],
            ]
            if actual is not None:
                references.append(actual["reference"])
            if len(set(references)) != 1:
                raise ValueError(f"reference probe counts differ for {name}, {v} views")
            entries.append(
                {
                    "views": v,
                    "decoder": a["replayed_field_iou"],
                    "lattice": a["lattice_score"]["iou"],
                    "mesh_iou": b["mesh_iou"],
                    "decoder_counts_equal": decoder == actual,
                    "lattice_counts_equal": refined == actual,
                }
            )
        rows[name] = entries
    joint_passes = {
        mode: sum(
            all(passes(r[mode], r["views"]) for r in entries)
            for entries in rows.values()
        )
        for mode in (*MODES, "mesh_iou")
    }
    if joint_passes["mesh_iou"] != mesh["mesh_joint"]:
        raise ValueError("could not reproduce the archived OBJ joint pass count")
    return {
        "assets": len(rows),
        "scored_obj": sum(
            row["mesh_iou"] is not None for entries in rows.values() for row in entries
        ),
        "joint_passes": joint_passes,
        "views": {
            view: {
                mode: disagreement([r[index] for r in rows.values()], mode)
                for mode in MODES
            }
            for index, view in enumerate(view_counts)
        },
        "rows": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lattice", type=Path, required=True)
    parser.add_argument("--obj", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = compare(args.lattice, args.obj)
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
