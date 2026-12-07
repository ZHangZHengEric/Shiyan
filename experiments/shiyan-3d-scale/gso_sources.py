"""Build a candidate list from the Google Scanned Objects preview catalog."""

import argparse
import json
from pathlib import Path
from urllib.parse import quote

import pyarrow.parquet as pq

BASE = "https://huggingface.co/datasets/hugging-3d/gso-objects/resolve/main/previews/"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = pq.read_table(args.catalog).to_pylist()
    groups = {}
    for row in sorted(
        rows, key=lambda row: (row["preview_glb_bytes"], row["object_id"])
    ):
        if not (2500 <= row["faces"] <= 80000 and row["flatness"] >= 0.10):
            continue
        name = row["object_id"]
        group = "gso:" + (row.get("group") or name)
        groups.setdefault(
            group,
            {
                "3dmodel_id": f"gso-{name}",
                "source_group": group,
                "url": BASE + quote(name, safe="") + ".glb",
                "textures": 1,
                "license": row["license"],
                "attribution": row["credit"],
            },
        )
    with args.output.open("w") as output:
        for entry in groups.values():
            output.write(json.dumps(entry) + "\n")
    print(f"{len(groups)} eligible scan groups")


if __name__ == "__main__":
    main()
