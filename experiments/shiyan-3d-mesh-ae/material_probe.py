"""Bake current image-conditioned material predictions onto an autoencoded mesh."""

import argparse
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import PropertyMock, patch

import numpy as np
import torch
import trimesh
from PIL import Image, ImageDraw

from shiyan.three_d.assets import Asset, read_glb
from shiyan.three_d.checkpoint import load_checkpoint
from shiyan.three_d.data import read_image
from shiyan.three_d.export import export_asset
from shiyan.three_d.model import ModelConfig, Shiyan3D, text_tokens


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def render_comparison(cases, output):
    sheet = Image.new("RGB", (632, 660), "#f2f4f7")
    draw = ImageDraw.Draw(sheet)
    for row, (label, path) in enumerate(cases):
        y = row * 220 + 3
        draw.text((8, y), label, fill="#192534")
        # The software preview rasterizes triangles and does not require a solid.
        with patch.object(
            trimesh.Trimesh,
            "is_watertight",
            new_callable=PropertyMock,
            return_value=True,
        ):
            asset = Asset(path)
        for col, yaw in enumerate((0.4, 2.2, 3.9)):
            shot = asset.render(202, yaw, 0.28, np.random.default_rng(121))
            sheet.paste(Image.fromarray(shot), (8 + col * 208, y + 17))
    sheet.save(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mesh", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--images", type=Path, nargs="+", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--texture-size", type=int, default=512)
    args = parser.parse_args()
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.20, device.index)

    checkpoint = load_checkpoint(args.checkpoint)
    config = ModelConfig(**checkpoint["config"])
    model = Shiyan3D(config)
    model.load_state_dict(checkpoint["model"])
    model.to(device).eval()
    del checkpoint
    images = torch.stack([read_image(path, config.image_size) for path in args.images])
    images = images[None].to(device)
    image_present = torch.ones(images.shape[:2], dtype=torch.bool, device=device)
    tokens = text_tokens("", config.text_bytes)[None].to(device)
    text_present = torch.zeros(1, dtype=torch.bool, device=device)

    with torch.inference_mode():
        model.encode(images, image_present, tokens, text_present)
        synchronize(device)
        start = perf_counter()
        planes = model.encode(images, image_present, tokens, text_present)
        synchronize(device)
    encode_seconds = perf_counter() - start

    mesh = trimesh.load_scene(args.mesh, process=False).to_geometry()
    vertices = np.asarray(mesh.vertices, dtype=np.float32)
    faces = np.asarray(mesh.faces)
    output = args.mesh.with_name("train-predicted-pbr.glb")
    # Feed the experimental decoder's output through the existing UV/PBR exporter.
    start = perf_counter()
    with patch("shiyan.three_d.export.extract_mesh", return_value=(vertices, faces)):
        export_asset(model, planes, output, texture_size=args.texture_size)
    synchronize(device)
    bake_seconds = perf_counter() - start
    header, _ = read_glb(output)
    pbr = header["materials"][0]["pbrMetallicRoughness"]
    assert {"baseColorTexture", "metallicRoughnessTexture"} <= pbr.keys()
    exported = trimesh.load_scene(output, process=False).to_geometry()
    assert len(mesh.faces) == len(exported.faces)
    report = {
        "device": torch.cuda.get_device_name(device)
        if device.type == "cuda"
        else str(device),
        "source_images": len(args.images),
        "image_encode_ms": round(1000 * encode_seconds, 2),
        "uv_pbr_glb_export_ms": round(1000 * bake_seconds, 2),
        "texture_size": args.texture_size,
        "faces": len(exported.faces),
        "textures": len(header.get("textures", [])),
    }
    output.with_name("materials.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)
    render_comparison(
        [
            ("Original textured GLB", args.reference),
            ("Mesh autoencoder geometry", args.mesh),
            ("Mesh autoencoder + predicted PBR", output),
        ],
        output.with_name("comparison.png"),
    )


if __name__ == "__main__":
    main()
