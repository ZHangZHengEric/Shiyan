"""Combine supervision for original and added assets without resampling either."""

import argparse
import json
from pathlib import Path

import numpy as np

from shiyan.three_d.assets import CONTAINMENT_METHOD
from shiyan.three_d.data import file_digest


def load_data(dataset, labels, kind):
    manifest = dataset / "manifest.json"
    contents = json.loads(manifest.read_text())
    rows = contents["assets"]
    expected = {
        row["digest"]
        for row in rows
        if kind in ("anchors", "albedo") or row["split"] == "train"
    }
    with np.load(labels, allow_pickle=False) as bundle:
        digests = bundle["digests"].tolist()
        if len(set(digests)) != len(digests) or set(digests) != expected:
            raise ValueError(f"{labels} assets do not match {manifest}")
        if kind in ("anchors", "uniform", "albedo", "grid-boundary"):
            if bundle["manifest_sha256"].item() != file_digest(manifest):
                raise ValueError(f"{labels} was generated for a different manifest")
        if kind == "albedo":
            patch_grid = int(bundle["patch_grid"].item())
            samples_per_axis = int(bundle["samples_per_axis"].item())
            colors = bundle["albedo"]
            if (
                patch_grid < 1
                or samples_per_axis < 1
                or colors.shape != (len(digests), contents["views"], patch_grid**2, 4)
                or not np.issubdtype(colors.dtype, np.floating)
                or not np.isfinite(colors).all()
                or (colors < 0).any()
                or (colors > 1).any()
            ):
                raise ValueError(f"{labels} has invalid visible base-color data")
            arrays = {
                "albedo": colors,
                "patch_grid": patch_grid,
                "samples_per_axis": samples_per_axis,
            }
        elif kind == "grid-boundary":
            side = int(bundle["grid_size"].item())
            indices, sdf = bundle["indices"], bundle["sdf"]
            if (
                side < 2
                or indices.ndim != 2
                or indices.shape != sdf.shape
                or len(indices) != len(digests)
                or not indices.size
                or not np.issubdtype(indices.dtype, np.integer)
                or indices.min() < 0
                or indices.max() >= side**3
                or not np.isfinite(sdf).all()
            ):
                raise ValueError(f"{labels} has invalid grid-boundary targets")
            arrays = {"indices": indices, "sdf": sdf, "grid_size": side}
        elif kind in ("anchors", "uniform"):
            if kind == "uniform" and (
                not bundle["uniform_only"].item()
                or bundle["reference_containment"].item() != CONTAINMENT_METHOD
            ):
                raise ValueError(
                    f"{labels} must contain uniform probes with current containment"
                )
            arrays = {"points": bundle["points"], "occupied": bundle["occupied"]}
            if arrays["occupied"].dtype != np.bool_ or arrays["occupied"].shape != (
                len(digests),
                len(arrays["points"]),
            ):
                raise ValueError(f"{labels} has invalid occupancy data")
        else:
            arrays = {"points": bundle["points"], "sdf": bundle["sdf"]}
            if (
                arrays["points"].shape[0] != len(digests)
                or arrays["points"].shape[-2:] != (3, 3)
                or arrays["sdf"].shape != arrays["points"].shape[:-1]
            ):
                raise ValueError(f"{labels} has invalid surface brackets")
    return digests, arrays


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--kind",
        choices=("anchors", "uniform", "brackets", "albedo", "grid-boundary"),
        required=True,
    )
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--base-labels", type=Path, required=True)
    parser.add_argument("--additions", type=Path, required=True)
    parser.add_argument("--addition-labels", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    first, base = load_data(args.base, args.base_labels, args.kind)
    second, added = load_data(args.additions, args.addition_labels, args.kind)
    digests = [*first, *second]
    manifest = args.dataset / "manifest.json"
    rows = json.loads(manifest.read_text())["assets"]
    expected = {
        row["digest"]
        for row in rows
        if args.kind in ("anchors", "albedo") or row["split"] == "train"
    }
    if len(expected) != len(digests) or set(digests) != expected:
        raise ValueError("the combined labels must cover the new split exactly once")
    if args.kind == "albedo":
        keys = ("patch_grid", "samples_per_axis")
        if any(base[key] != added[key] for key in keys):
            raise ValueError(
                "both archives must use the same visible base-color sampling"
            )
        arrays = {
            "albedo": np.concatenate((base["albedo"], added["albedo"])),
            "manifest_sha256": file_digest(manifest),
            **{key: base[key] for key in keys},
        }
    elif args.kind == "grid-boundary":
        if base["grid_size"] != added["grid_size"]:
            raise ValueError(
                "both grid-boundary archives must describe the same lattice"
            )
        arrays = {
            name: np.concatenate((base[name], added[name]))
            for name in ("indices", "sdf")
        }
        arrays.update(
            grid_size=base["grid_size"], manifest_sha256=file_digest(manifest)
        )
    elif args.kind in ("anchors", "uniform"):
        if not np.array_equal(base["points"], added["points"]):
            raise ValueError("both archives must use identical XYZ probes")
        arrays = {
            "points": base["points"],
            "occupied": np.concatenate((base["occupied"], added["occupied"])),
            "manifest_sha256": file_digest(manifest),
        }
        if args.kind == "uniform":
            arrays["uniform_only"] = True
            arrays["reference_containment"] = CONTAINMENT_METHOD
    else:
        arrays = {
            name: np.concatenate((base[name], added[name]))
            for name in ("points", "sdf")
        }
    if args.output.exists():
        raise ValueError("use a new labels output")
    temporary = args.output.with_suffix(args.output.suffix + ".partial")
    with temporary.open("xb") as output:
        np.savez_compressed(output, digests=np.array(digests), **arrays)
    temporary.replace(args.output)
    print(
        json.dumps(
            {"original": len(first), "added": len(second), "combined": len(digests)}
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
