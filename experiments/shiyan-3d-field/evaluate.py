"""Evaluate a Shiyan 3D checkpoint on fixed views and export qualitative comparisons."""

import argparse
from collections import Counter
import json
from itertools import combinations
from pathlib import Path
from unittest.mock import PropertyMock, patch

import numpy as np
import torch
import trimesh
from PIL import Image, ImageDraw
from scipy.spatial import cKDTree

from shiyan.three_d.assets import Asset
from shiyan.three_d.checkpoint import load_checkpoint
from shiyan.three_d.data import image_tensor
from shiyan.three_d.export import export_asset, extract_mesh, sample_material
from shiyan.three_d.model import ModelConfig, Shiyan3D, text_tokens


def occupancy_iou(first, second):
    union = (first | second).sum()
    return float((first & second).sum() / union) if union else None


def model_scores(model, planes, truth, seed):
    rng = np.random.default_rng(seed)
    points = rng.uniform(-1, 1, (32768, 3)).astype(np.float32)
    inside = truth.contains(points)
    predicted = (
        model.sdf(planes, torch.as_tensor(points, device=planes.device)[None])[0]
        .cpu()
        .numpy()
        < 0
    )
    surface, face_ids = trimesh.sample.sample_surface(truth.mesh, 8192, seed=seed)
    barycentric = trimesh.triangles.points_to_barycentric(
        truth.mesh.triangles[face_ids], surface
    )
    reference_material = truth.materials_at(face_ids, barycentric)
    material = sample_material(model, planes, surface.astype(np.float32), 32768)
    scores = {
        "occupancy_iou": occupancy_iou(inside, predicted),
        "base_color_mae_linear": float(
            np.abs(material[:, :3] - reference_material[:, :3]).mean()
        ),
        "roughness_mae": float(
            np.abs(material[:, 3] - reference_material[:, 3]).mean()
        ),
        "metallic_mae": float(np.abs(material[:, 4] - reference_material[:, 4]).mean()),
    }
    return scores, surface, inside, predicted


def mesh_scores(vertices, faces, surface, seed):
    mesh = trimesh.Trimesh(vertices, faces, process=False)
    pieces = trimesh.graph.connected_components(
        mesh.edges_unique, nodes=np.arange(len(vertices))
    )
    labels = np.empty(len(vertices), dtype=np.int64)
    for index, piece in enumerate(pieces):
        labels[piece] = index
    face_counts = np.bincount(labels[faces[:, 0]])
    predicted_surface, _ = trimesh.sample.sample_surface(mesh, 8192, seed=seed + 1)
    return mesh, {
        "faces": len(faces),
        "components": len(pieces),
        "largest_component_face_fraction": float(face_counts.max() / len(faces)),
        "watertight": bool(mesh.is_watertight),
        "surface_distance": float(
            (
                cKDTree(surface).query(predicted_surface)[0].mean()
                + cKDTree(predicted_surface).query(surface)[0].mean()
            )
            / 2
        ),
    }


def preview(mesh_file):
    # Rendering ray hits does not require closed topology. Preserve predicted pose.
    with patch.object(
        trimesh.Trimesh, "is_watertight", new_callable=PropertyMock, return_value=True
    ):
        asset = Asset(mesh_file)
    mesh = trimesh.load_scene(mesh_file, process=False).to_geometry()
    scale = mesh.extents.max() / 1.5
    for part in (asset.mesh, *asset.parts):
        part.vertices = part.vertices * scale + mesh.bounds.mean(axis=0)
    return asset


def comparison(path, case, images, truth, predicted):
    size = 172
    sheet = Image.new("RGB", (4 * (size + 4) + 8, 595), "#f3f4f6")
    draw = ImageDraw.Draw(sheet)
    draw.text((8, 5), f"{case} / four input views", fill="#182432")
    for index, pixels in enumerate(images):
        sheet.paste(Image.fromarray(pixels).resize((size, size)), (8 + index * 176, 23))
    for row, (label, asset) in enumerate(
        (("Reference GLB", truth), ("Prediction", predicted))
    ):
        y = 209 + row * 193
        draw.text((8, y), label, fill="#182432")
        if asset is not None:
            for col, yaw in enumerate((0.4, 2.2, 3.9)):
                frame = asset.render(size, yaw, 0.28, np.random.default_rng(121))
                sheet.paste(Image.fromarray(frame), (8 + col * 176, y + 16))
    sheet.save(path)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pbr-assets", nargs="*", default=[])
    parser.add_argument("--previews-per-split", type=int, default=3)
    args = parser.parse_args()
    torch.cuda.set_per_process_memory_fraction(0.20)
    checkpoint = load_checkpoint(args.checkpoint)
    config = ModelConfig(**checkpoint["config"])
    model = Shiyan3D(config)
    model.load_state_dict(checkpoint["model"])
    model.cuda().eval()
    epoch = checkpoint["epoch"]
    del checkpoint
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((args.dataset / "manifest.json").read_text())
    sources = {
        row["digest"]: Path(row["path"])
        for row in json.loads((args.dataset / "preparation.json").read_text())[
            "sources"
        ]
    }
    toc = []
    pending_bakes = []
    occupancy = []
    previews = Counter()
    for row in manifest["assets"]:
        source = sources[row["digest"]]
        case = f"{row['split']}-{source.stem}"
        case_dir = args.output / case
        show = (
            previews[row["split"]] < args.previews_per_split
            or source.stem in args.pbr_assets
        )
        if show:
            previews[row["split"]] += 1
            case_dir.mkdir(exist_ok=True)
        selected = np.random.default_rng(955).choice(
            manifest["views"], size=4, replace=False
        )
        with np.load(args.dataset / row["file"], allow_pickle=False) as cached:
            images = cached["images"][selected]
        input_tensor = torch.stack([image_tensor(image) for image in images])[
            None
        ].cuda()
        planes = model.encode(
            input_tensor,
            torch.ones(1, 4, dtype=torch.bool, device="cuda"),
            text_tokens("", config.text_bytes)[None].cuda(),
            torch.zeros(1, dtype=torch.bool, device="cuda"),
        )
        if show:
            for index, image in enumerate(images, 1):
                Image.fromarray(image).save(case_dir / f"input-{index}.png")
        truth = Asset(source)
        scores, surface, inside, predicted_inside = model_scores(
            model, planes, truth, 1729
        )
        occupancy.append((case, inside, predicted_inside))
        scores.update(
            {"asset": source.stem, "split": row["split"], "views": selected.tolist()}
        )
        predicted = None
        try:
            vertices, faces = extract_mesh(model, planes, 128, 32768)
        except ValueError as error:
            scores["mesh_error"] = str(error)
        else:
            mesh, metrics = mesh_scores(vertices, faces, surface, 1729)
            scores.update(metrics)
            if show:
                rgb = sample_material(model, planes, vertices, 32768)[:, :3]
                mesh.visual.vertex_colors = (rgb * 255).round().astype(np.uint8)
                mesh_file = case_dir / "prediction.glb"
                mesh.export(mesh_file)
                predicted = preview(mesh_file)
            if source.stem in args.pbr_assets:
                pending_bakes.append((case_dir, planes, vertices, faces))
        if show:
            comparison(case_dir / "comparison.png", case, images, truth, predicted)
        toc.append(scores)
        print(json.dumps(scores), flush=True)
    pairwise = [
        {
            "cases": [first[0], second[0]],
            "reference_iou": occupancy_iou(first[1], second[1]),
            "prediction_iou": occupancy_iou(first[2], second[2]),
        }
        for first, second in combinations(occupancy, 2)
    ]
    report = {"checkpoint_epoch": epoch, "assets": toc, "pairwise_occupancy": pairwise}
    (args.output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    for case_dir, planes, vertices, faces in pending_bakes:
        with patch(
            "shiyan.three_d.export.extract_mesh", return_value=(vertices, faces)
        ):
            export_asset(model, planes, case_dir / "prediction-pbr.glb")


if __name__ == "__main__":
    main()
