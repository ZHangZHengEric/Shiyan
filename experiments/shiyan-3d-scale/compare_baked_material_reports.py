"""Compare base color across actual GLB bakes with identical evaluation settings."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
import json
import mmap
from pathlib import Path
import struct

import numpy as np
from PIL import Image


SCORING_FIELDS = (
    "geometry",
    "manifest_sha256",
    "resolution",
    "mesh_extraction",
    "marching_field_shift",
    "texture_size",
    "atlas_face_group_size",
    "render_views",
    "split",
    "view_source",
    "views",
    "render_order",
)
COVERAGE = "matched_fraction_within_0_025"
METRICS = (
    "baked_srgb_mae_255_on_matches",
    "matched_fraction_with_srgb_mae_16",
    "matched_fraction_with_srgb_mae_32",
)


def read_report(path, *, split="val"):
    report = json.loads(path.read_text())
    names = report.get("variant_names") or report.get("calibrations")
    if not names or len(names) != len(set(names)):
        raise ValueError(f"{path} needs distinct variant names")
    if any(key not in report for key in SCORING_FIELDS):
        raise ValueError(f"{path} is missing the bake and scoring settings")
    rows = {}
    for row in report["rows"]:
        asset = row["asset"]
        scores = row.get("scores")
        if asset in rows or not isinstance(scores, list) or len(scores) != len(names):
            raise ValueError(f"{path} requires one complete result for each asset")
        for score in scores:
            values = [score.get(field) for field in (*METRICS, COVERAGE)]
            if any(value is None or not np.isfinite(value) for value in values):
                raise ValueError(f"{path} has missing surface measurements for {asset}")
        rows[asset] = dict(zip(names, scores, strict=True))
    if (
        report["split"] != split
        or report["view_source"] != "held-out"
        or report["asset_start"] != 0
        or report["assets"] != report["split_assets"]
        or report["assets"] != report["scored"]
        or report["assets"] != report["matched"]
        or report["assets"] != len(rows)
        or not rows
    ):
        raise ValueError(f"{path} must contain a complete evaluation of {split} assets")
    return report, rows, names


def glb_signatures(path, *, texture_size=None):
    with (
        path.open("rb") as stream,
        mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as payload,
    ):
        magic, version, size = struct.unpack_from("<4sII", payload)
        json_size, json_kind = struct.unpack_from("<I4s", payload, 12)
        offset = 20 + json_size
        binary_size, binary_kind = struct.unpack_from("<I4s", payload, offset)
        if (magic, version, size, json_kind, binary_kind, offset + 8 + binary_size) != (
            b"glTF",
            2,
            len(payload),
            b"JSON",
            b"BIN\x00",
            len(payload),
        ):
            raise ValueError(f"invalid baked GLB at {path}")
        doc = json.loads(payload[20:offset])

        def buffer_bounds(index):
            view = doc["bufferViews"][index]
            start = offset + 8 + view.get("byteOffset", 0)
            end = start + view["byteLength"]
            if view.get("buffer", 0) or end > size:
                raise ValueError(f"invalid embedded buffer in {path}")
            return start, end

        def buffer_signature(index):
            start, end = buffer_bounds(index)
            view = doc["bufferViews"][index]
            return view.get("byteStride"), sha256(payload[start:end]).hexdigest()

        def accessor(index):
            value = doc["accessors"][index]
            if "sparse" in value:
                raise ValueError(f"sparse accessor in {path}")
            return {**value, "bufferView": buffer_signature(value["bufferView"])}

        base_color_sizes = []

        def material(value):
            if not isinstance(value, dict):
                return value
            result = {}
            for key, item in value.items():
                if (
                    key.endswith("Texture")
                    and isinstance(item, dict)
                    and "index" in item
                ):
                    item = dict(item)
                    index = item.pop("index")
                    if key == "baseColorTexture" and texture_size is not None:
                        image = doc["images"][doc["textures"][index]["source"]]
                        start, end = buffer_bounds(image["bufferView"])
                        with Image.open(BytesIO(payload[start:end])) as bitmap:
                            base_color_sizes.append(bitmap.size)
                    if key != "baseColorTexture":
                        texture = dict(doc["textures"][index])
                        image = doc["images"][texture["source"]]
                        texture["source"] = {
                            **image,
                            "bufferView": buffer_signature(image["bufferView"]),
                        }
                        if "sampler" in texture:
                            texture["sampler"] = doc["samplers"][texture["sampler"]]
                        item["index"] = texture
                    result[key] = item
                else:
                    result[key] = material(item)
            return result

        geometry = [
            (
                part.get("mode", 4),
                part.get("material"),
                accessor(part["indices"]),
                {key: accessor(index) for key, index in part["attributes"].items()},
            )
            for mesh in doc["meshes"]
            for part in mesh["primitives"]
        ]
        materials = [material(value) for value in doc["materials"]]
        if texture_size is not None and (
            not base_color_sizes
            or set(base_color_sizes) != {(texture_size, texture_size)}
        ):
            raise ValueError(f"incorrect base color texture size in {path}")
        return (doc["nodes"], doc["scenes"], geometry), materials


def atlas_signature(geometry):
    nodes, scenes, primitives = geometry
    return (
        nodes,
        scenes,
        [
            (
                mode,
                material,
                indices,
                {k: v for k, v in attributes.items() if k != "NORMAL"},
            )
            for mode, material, indices, attributes in primitives
        ],
    )


def verify_glb_pairs(
    baseline_path,
    variant,
    candidate_path,
    variants,
    assets,
    *,
    atlas_only=False,
    texture_sizes=(None, None),
):
    def verify_asset(asset):
        filename = f"{asset}.glb"
        reference_geometry, _ = glb_signatures(
            baseline_path.parent / variant / filename, texture_size=texture_sizes[0]
        )
        common_pbr = None
        common_geometry = None
        for name in variants:
            geometry, pbr = glb_signatures(
                candidate_path.parent / name / filename, texture_size=texture_sizes[1]
            )
            comparable = atlas_signature(geometry) if atlas_only else geometry
            reference = (
                atlas_signature(reference_geometry)
                if atlas_only
                else reference_geometry
            )
            if comparable != reference:
                raise ValueError(
                    f"GLB geometry or UVs differ for {asset!r} in {name!r}"
                )
            if common_pbr is None:
                common_pbr = pbr
                common_geometry = geometry
            elif pbr != common_pbr:
                raise ValueError(
                    f"non-base-color PBR differs for {asset!r} in {name!r}"
                )
            elif geometry != common_geometry:
                raise ValueError(
                    f"GLB normals differ among the new bakes for {asset!r}"
                )
        return common_geometry != reference_geometry

    with ThreadPoolExecutor(max_workers=4) as workers:
        differing = sum(workers.map(verify_asset, assets))
    return len(assets) * len(variants), differing


def compare(
    baseline_path,
    baseline_variant,
    candidate_path,
    verify_files=False,
    *,
    verify_atlas=False,
    compare_texture_sizes=False,
):
    reference, baseline_rows, baseline_names = read_report(baseline_path)
    candidate, candidate_rows, candidate_names = read_report(candidate_path)
    if baseline_variant not in baseline_names:
        raise ValueError(f"{baseline_path} has no variant {baseline_variant!r}")
    if compare_texture_sizes:
        expected_atlas = baseline_path.parent / baseline_variant
        if (
            candidate_names != [baseline_variant]
            or candidate.get("appearance") != reference.get("appearance")
            or candidate.get("atlas_reference_texture_size")
            != reference["texture_size"]
            or Path(candidate.get("atlas_reference", "")).resolve()
            != expected_atlas.resolve()
            or reference["texture_size"] == candidate["texture_size"]
        ):
            raise ValueError(
                "texture size comparisons require the same material variant and source atlas"
            )
    for field in SCORING_FIELDS:
        if compare_texture_sizes and field == "texture_size":
            continue
        if candidate[field] != reference[field]:
            raise ValueError(f"evaluation settings differ at {field}")
    if baseline_rows.keys() != candidate_rows.keys():
        raise ValueError("the reports do not contain the same validation assets")

    assets = sorted(baseline_rows)
    expected = [baseline_rows[asset][baseline_variant] for asset in assets]
    draws = np.random.default_rng(10621).integers(
        len(assets), size=(20_000, len(assets))
    )
    summaries = {}
    for variant in candidate_names:
        current = [candidate_rows[asset][variant] for asset in assets]
        for asset, left, right in zip(assets, expected, current, strict=True):
            if (
                left.get("surface_samples") is None
                or left["surface_samples"] != right.get("surface_samples")
                or left[COVERAGE] != right[COVERAGE]
            ):
                raise ValueError(
                    f"surface matching differs for {asset!r} in {variant!r}"
                )

        changes = {}
        for metric in METRICS:
            a = np.array([row[metric] for row in expected])
            b = np.array([row[metric] for row in current])
            difference = b - a
            favorable = difference < 0 if metric == METRICS[0] else difference > 0
            changes[metric] = {
                "baseline": float(a.mean()),
                "candidate": float(b.mean()),
                "paired_change": float(difference.mean()),
                "paired_ci95": np.quantile(
                    difference[draws].mean(axis=1), [0.025, 0.975]
                ).tolist(),
                "improved_assets": int(favorable.sum()),
            }
        summaries[variant] = changes

    result = {
        "baseline_report": str(baseline_path),
        "baseline_variant": baseline_variant,
        "candidate_report": str(candidate_path),
        "views": reference["views"],
        "assets": len(assets),
        "matched_reference_surface": float(np.mean([r[COVERAGE] for r in expected])),
        "candidates": summaries,
    }
    if compare_texture_sizes:
        result["texture_sizes"] = [reference["texture_size"], candidate["texture_size"]]
    if verify_files or verify_atlas or compare_texture_sizes:
        pairs, normal_differences = verify_glb_pairs(
            baseline_path,
            baseline_variant,
            candidate_path,
            candidate_names,
            assets,
            atlas_only=verify_atlas,
            texture_sizes=tuple(result["texture_sizes"])
            if compare_texture_sizes
            else (None, None),
        )
        if verify_atlas:
            result["verified_atlas_pairs"] = pairs
            result["external_normal_mismatch_assets"] = normal_differences
        else:
            result["verified_glb_pairs"] = pairs
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--baseline-variant", required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    verification = parser.add_mutually_exclusive_group()
    verification.add_argument("--verify-glb", action="store_true")
    verification.add_argument(
        "--verify-atlas",
        action="store_true",
        help="Verify the shared UV atlas and report external normal differences",
    )
    verification.add_argument(
        "--compare-texture-sizes",
        action="store_true",
        help="Compare a single material on one atlas at two texture sizes and verify GLB geometry",
    )
    args = parser.parse_args()
    if args.baseline.is_dir():
        args.baseline /= "metrics.json"
    if args.candidate.is_dir():
        args.candidate /= "metrics.json"
    print(
        json.dumps(
            compare(
                args.baseline,
                args.baseline_variant,
                args.candidate,
                args.verify_glb,
                verify_atlas=args.verify_atlas,
                compare_texture_sizes=args.compare_texture_sizes,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
