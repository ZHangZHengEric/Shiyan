"""Build labeled Objaverse candidates from the uncompressed engine assets."""

import argparse
from collections import defaultdict
from itertools import zip_longest
import json
from pathlib import Path
from urllib.parse import quote


BASE = "https://huggingface.co/datasets/rxr1/objaverse-clean-glb/resolve/main/"
CATEGORIES = {
    "animals-pets",
    "cars-vehicles",
    "electronics-gadgets",
    "fashion-style",
    "food-drink",
    "furniture-home",
    "nature-plants",
    "science-technology",
}


def build_candidates(
    rows, *, extra_categories=(), minimum_triangles=2500, maximum_triangles=95000
):
    categories = defaultdict(list)
    wanted = CATEGORIES.union(extra_categories)
    for row in rows:
        if row["category"] not in wanted or row["license"] not in (
            "CC-BY-4.0",
            "CC0-1.0",
        ):
            continue
        sizes = row["original_extents"]
        path = row["files"].get("engine", "")
        if (
            not path.startswith("engine/")
            or not path.endswith(".glb")
            or not 0 < row["engine_bytes"] <= 24 * 1024 * 1024
            or not minimum_triangles <= row["triangles"] <= maximum_triangles
            or not sizes
            or len(sizes) != 3
            or max(sizes) <= 0
            or min(sizes) < 0.1 * max(sizes)
            or row["animations"]
            or not row["authors"]
        ):
            continue
        categories[row["category"]].append(row)
    ordered = [
        sorted(group, key=lambda item: (-item["quality_score"], item["uid"]))
        for _, group in sorted(categories.items())
    ]
    for group in zip_longest(*ordered):
        for row in group:
            if row is None:
                continue
            yield {
                "3dmodel_id": f"objaverse-{row['uid']}",
                "source_group": f"objaverse:{row['uid']}",
                "url": BASE + quote(row["files"]["engine"], safe="/"),
                "textures": 1,
                "faces": row["triangles"],
                "license": row["license"],
                "attribution": (
                    f"{row['title']} by {row['authors']}. "
                    f"Original: {row['source_url']}. License: {row['license_url']}. "
                    "Objaverse 1.0, converted and normalized by CodePawl; used for rendered training views."
                ),
            }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--extra-category", action="append", default=[])
    parser.add_argument("--minimum-triangles", type=int, default=2500)
    parser.add_argument("--maximum-triangles", type=int, default=95000)
    args = parser.parse_args()
    if not 1 <= args.minimum_triangles <= args.maximum_triangles:
        parser.error("triangle limits must be positive and ordered")
    with args.metadata.open() as source:
        candidates = list(
            build_candidates(
                map(json.loads, source),
                extra_categories=args.extra_category,
                minimum_triangles=args.minimum_triangles,
                maximum_triangles=args.maximum_triangles,
            )
        )
    if not candidates or len({row["3dmodel_id"] for row in candidates}) != len(
        candidates
    ):
        raise ValueError(
            "candidate index must be nonempty and have distinct Objaverse UIDs"
        )
    with args.output.open("x") as output:
        for candidate in candidates:
            output.write(json.dumps(candidate) + "\n")
    print(f"{len(candidates)} Objaverse candidates")


if __name__ == "__main__":
    main()
