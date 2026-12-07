"""Compare an RGB-only dark-tone guard on already baked GLBs with identical UVs."""

import argparse
from io import BytesIO
import json
from pathlib import Path
import struct

import numpy as np
from PIL import Image

from compare_baked_material_reports import glb_signatures, read_report


def read_glb(path):
    data = path.read_bytes()
    magic, version, size, json_size, json_kind = struct.unpack_from("<4sIIII", data)
    start = 20 + json_size
    bin_size, bin_kind = struct.unpack_from("<II", data, start)
    if (magic, version, size, json_kind, bin_kind, start + 8 + bin_size) != (
        b"glTF",
        2,
        len(data),
        0x4E4F534A,
        0x004E4942,
        len(data),
    ):
        raise ValueError(f"Unsupported GLB layout in {path}")
    document = json.loads(data[20:start])
    if len(document["buffers"]) != 1 or "uri" in document["buffers"][0]:
        raise ValueError(f"Expected exactly one embedded buffer in {path}")
    return document, data[start + 8 :]


def base_images(document):
    materials = [
        m["pbrMetallicRoughness"]["baseColorTexture"]["index"]
        for m in document["materials"]
    ]
    return [document["textures"][index]["source"] for index in materials]


def pixels(document, data, image_index):
    entry = document["images"][image_index]
    view = document["bufferViews"][entry["bufferView"]]
    start = view.get("byteOffset", 0)
    end = start + view["byteLength"]
    if view["buffer"] != 0 or not 0 <= start < end <= len(data):
        raise ValueError("Invalid embedded base-color image buffer")
    with Image.open(BytesIO(data[start:end])) as image:
        return np.asarray(image.convert("RGBA"))


def protect(before, after):
    if before.shape != after.shape or not np.array_equal(before[..., 3], after[..., 3]):
        raise ValueError("Base-color images must use the same dimensions and alpha")
    # The guard only reads the baseline prediction. Keep it below 20% brightness
    # and retain the full correction at 40%, with a smooth transition between them.
    brightness = before[..., :3].mean(axis=-1, keepdims=True) / 255
    fade = ((brightness - 0.2) / 0.2).clip(0, 1)
    fade = fade * fade * (3 - 2 * fade)
    result = before.copy()
    result[..., :3] = np.rint(
        before[..., :3] + fade * (after[..., :3].astype(float) - before[..., :3])
    )
    return result


def write_guarded(source, candidate, output):
    base_doc, binary = read_glb(source)
    new_doc, new_binary = read_glb(candidate)
    image_pairs = {}
    for old, new in zip(base_images(base_doc), base_images(new_doc), strict=True):
        if image_pairs.setdefault(old, new) != new:
            raise ValueError("Inconsistent sharing of paired base-color images")
    data = bytearray(binary)
    for old, new in image_pairs.items():
        before = pixels(base_doc, binary, old)
        after = pixels(new_doc, new_binary, new)
        result = protect(before, after)
        if np.array_equal(before, result):
            continue
        png = BytesIO()
        Image.fromarray(result).save(png, format="PNG")
        payload = png.getvalue()
        view = {"buffer": 0, "byteOffset": len(data), "byteLength": len(payload)}
        base_doc["images"][old].update(
            bufferView=len(base_doc["bufferViews"]), mimeType="image/png"
        )
        base_doc["bufferViews"].append(view)
        data.extend(payload)
        data.extend(b"\0" * (-len(data) % 4))
    base_doc["buffers"][0]["byteLength"] = len(data)
    metadata = json.dumps(base_doc, separators=(",", ":")).encode()
    metadata += b" " * (-len(metadata) % 4)
    temporary = output.with_suffix(".tmp")
    with temporary.open("wb") as stream:
        stream.write(
            struct.pack(
                "<4sIIII",
                b"glTF",
                2,
                28 + len(metadata) + len(data),
                len(metadata),
                0x4E4F534A,
            )
        )
        stream.write(metadata)
        stream.write(struct.pack("<II", len(data), 0x004E4942))
        stream.write(data)
    if glb_signatures(temporary) != glb_signatures(source):
        raise ValueError(
            f"Color guard changed geometry or other material channels in {source}"
        )
    temporary.replace(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline", "candidate", "verified-pair", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    baseline_name = "photo-surface-projection"
    candidate_name = "photo-residual-propagation"
    baseline, sources, _ = read_report(args.baseline)
    candidate, targets, variants = read_report(args.candidate)
    pair = json.loads(args.verified_pair.read_text())
    if (
        args.output.exists()
        or candidate_name not in pair["candidates"]
        or pair["baseline_variant"] != baseline_name
        or "verified_glb_pairs" not in pair
        or baseline["views"] != candidate["views"]
        or set(sources) != set(targets)
        or pair["assets"] != len(sources)
        or len(sources) != 50
        or [
            Path(pair[f"{side}_report"]).resolve() for side in ("baseline", "candidate")
        ]
        != [p.resolve() for p in (args.baseline, args.candidate)]
    ):
        parser.error(
            "use a new output and the matching strictly verified 50-asset atlas pair"
        )
    args.output.mkdir(parents=True)
    for variant in variants:
        if variant != candidate_name:
            (args.output / variant).symlink_to(
                (args.candidate.parent / variant).resolve()
            )
    output = args.output / candidate_name
    output.mkdir()
    for asset in sorted(sources):
        filename = f"{asset}.glb"
        write_guarded(
            args.baseline.parent / baseline_name / filename,
            args.candidate.parent / candidate_name / filename,
            output / filename,
        )
    print(
        json.dumps(
            {"guarded_glbs": len(sources), "baseline_and_full_brightness": [0.2, 0.4]}
        )
    )


if __name__ == "__main__":
    main()
