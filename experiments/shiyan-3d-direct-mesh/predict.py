"""Export learned meshes from images and audit the actual OBJ files."""

import argparse
import json
from pathlib import Path
from statistics import mean

import numpy as np
from PIL import Image
import torch
import trimesh

from model import DirectMesh
from shiyan.three_d.assets import Asset, linear_to_srgb
from shiyan.three_d.data import atomic_write, read_image


def combined_checkpoint(geometry_path, images_path):
    geometry = torch.load(geometry_path, map_location="cpu", weights_only=True)
    images = torch.load(images_path, map_location="cpu", weights_only=True)
    if [row["digest"] for row in geometry["assets"]] != [
        row["digest"] for row in images["assets"]
    ]:
        raise ValueError("image labels and mesh slots use different asset orders")
    return {
        "assets": [
            {"name": row["name"], "digest": row["digest"]} for row in geometry["assets"]
        ],
        "vertex_counts": geometry["vertex_counts"],
        "face_counts": geometry["face_counts"],
        "input_size": images["input_size"],
        "geometry_fit": {
            "max_vertex_error": geometry["max_vertex_error"],
            "wrong_corners": geometry["wrong_corners"],
        },
        "image_fit": images["metrics"],
        "training_view_check": images.get("training_view_check"),
        "state": {
            **{
                f"mesh_decoder.{key}": value for key, value in geometry["state"].items()
            },
            **{f"image_encoder.{key}": value for key, value in images["state"].items()},
        },
    }


def load_model(checkpoint, device):
    model = DirectMesh(checkpoint["vertex_counts"], checkpoint["face_counts"])
    model.load_state_dict(checkpoint["state"])
    return model.to(device).eval()


def write_obj(prediction, path):
    if path.suffix.lower() != ".obj":
        raise ValueError("output filename must end in .obj")
    vertices, faces, colors = [tensor.detach().cpu().numpy() for tensor in prediction]
    path.parent.mkdir(parents=True, exist_ok=True)
    if (
        not np.isfinite(vertices).all()
        or faces.min() < 0
        or faces.max() >= len(vertices)
    ):
        raise ValueError("model predicted invalid mesh data")
    mesh = trimesh.Trimesh(vertices, faces, process=False)
    mesh.visual.vertex_colors = (linear_to_srgb(colors) * 255).round().astype(np.uint8)
    contents = trimesh.exchange.obj.export_obj(
        mesh, include_normals=True, include_texture=False
    )
    atomic_write(path, contents.encode("utf-8"))


def read_mesh(file):
    mesh = trimesh.load_mesh(file, process=False)
    if (
        not isinstance(mesh, trimesh.Trimesh)
        or not len(mesh.faces)
        or not np.isfinite(mesh.vertices).all()
        or not mesh.is_watertight
        or not mesh.is_winding_consistent
        or not mesh.nondegenerate_faces().all()
    ):
        raise ValueError(f"invalid round-trip OBJ: {file}")
    return mesh


def shape_samples(mesh, seed):
    rng = np.random.default_rng(seed)
    world = rng.uniform(-1, 1, (131072, 3))
    surface, faces = trimesh.sample.sample_surface(mesh, 32768, seed=seed + 1)
    near = surface + rng.normal(0, 0.008, surface.shape)
    # Query both sides of local faces so thin objects receive interior samples.
    offsets = rng.uniform(0.0001, 0.004, (len(surface), 1)) * mesh.face_normals[faces]
    return {
        "uniform": world,
        "near_surface": np.concatenate((near, surface + offsets, surface - offsets)),
    }


def iou(expected, predicted):
    union = (expected | predicted).sum()
    return float((expected & predicted).sum() / union) if union else None


@torch.inference_mode()
def evaluate(args):
    data = combined_checkpoint(args.geometry, args.images)
    model = load_model(data, args.device)
    args.output.mkdir(parents=True, exist_ok=True)
    torch.save(data, args.output / "model.pt")
    manifest = json.loads((args.views / "manifest.json").read_text())
    report = []
    for index, row in enumerate(manifest):
        info = {"asset": row["name"], "groups": []}
        source = Asset(Path(row["source"])).solid
        samples = shape_samples(source, 24125 + index)
        expected = {name: source.contains(points) for name, points in samples.items()}
        previous_predictions = {}
        with np.load(
            args.views / f"{row['digest']}.npz", allow_pickle=False
        ) as data_file:
            groups = [
                ("train", 0, data_file["train"][[1, 4, 7, 10]]),
                *(
                    ("unseen_views", group, images)
                    for group, images in enumerate(
                        np.array_split(data_file["test"], len(data_file["test"]) // 4)
                    )
                ),
                ("unseen_eight_views", 0, data_file["test"][:8]),
            ]
        for split, group, images in groups:
            tensor = (
                torch.as_tensor(images, device=args.device).permute(0, 3, 1, 2).float()
                / 127.5
                - 1
            )
            predicted_index, output = model(tensor)
            filename = (
                f"{row['name']}.obj"
                if group == 0
                else f"{row['name']}-group-{group + 1}.obj"
            )
            target = args.output / split / filename
            write_obj(output, target)
            mesh = read_mesh(target)
            if predicted_index not in previous_predictions:
                previous_predictions[predicted_index] = {
                    name: iou(expected[name], mesh.contains(points))
                    for name, points in samples.items()
                }
            scores = previous_predictions[predicted_index]
            scored = [value for value in scores.values() if value is not None]
            info["groups"].append(
                {
                    "split": split,
                    "group": group + 1,
                    "images": len(images),
                    "selected": data["assets"][predicted_index]["name"],
                    "correct": predicted_index == index,
                    **scores,
                    "minimum_iou": min(scored) if scored else None,
                    "faces": len(mesh.faces),
                    "vertices": len(mesh.vertices),
                    "watertight": True,
                    "obj": str(target.relative_to(args.output)),
                }
            )
            if row["name"] in ("B075Z8FV7N", "B07BZR1KV6") and group == 0:
                evidence = args.output / "examples" / split / row["name"]
                evidence.mkdir(parents=True, exist_ok=True)
                for number, rgb in enumerate(images, start=1):
                    Image.fromarray(rgb).save(evidence / f"input-{number}.png")
        print(json.dumps(info), flush=True)
        report.append(info)

    splits = {}
    for split in ("train", "unseen_views", "unseen_eight_views"):
        groups = [
            item for row in report for item in row["groups"] if item["split"] == split
        ]
        values = [
            row["minimum_iou"] for row in groups if row["minimum_iou"] is not None
        ]
        splits[split] = {
            "assets": len(report),
            "groups": len(groups),
            "correct": sum(row["correct"] for row in groups),
            "minimum_iou": min(values) if values else None,
            "mean_iou": mean(values) if values else None,
            "at_least_0_90": sum(value >= 0.90 for value in values),
        }
    result = {
        "train_assets": len(report),
        "geometry_fit": data["geometry_fit"],
        "image_fit": data["image_fit"],
        "training_view_check": data["training_view_check"],
        "iou": "Minimum of available uniform and near-surface occupancy IoUs, measured on loaded OBJ",
        "splits": splits,
        "assets": report,
    }
    (args.output / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(splits, indent=2), flush=True)


@torch.inference_mode()
def generate(args):
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = load_model(state, args.device)
    images = torch.stack(
        [read_image(file, state["input_size"]) for file in args.image]
    ).to(args.device)
    index, prediction = model(images)
    write_obj(prediction, args.output)
    read_mesh(args.output)
    print(
        json.dumps(
            {"selected": state["assets"][index]["name"], "obj": str(args.output)}
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    tasks = parser.add_subparsers(dest="task", required=True)
    metrics = tasks.add_parser("evaluate")
    metrics.add_argument("--geometry", type=Path, required=True)
    metrics.add_argument("--images", type=Path, required=True)
    metrics.add_argument("--views", type=Path, required=True)
    metrics.add_argument("--output", type=Path, required=True)
    metrics.add_argument("--device", default="cuda")
    metrics.set_defaults(run=evaluate)
    inference = tasks.add_parser("generate")
    inference.add_argument("--checkpoint", type=Path, required=True)
    inference.add_argument("--image", type=Path, action="append", required=True)
    inference.add_argument("--output", type=Path, required=True)
    inference.add_argument("--device", default="cuda")
    inference.set_defaults(run=generate)
    args = parser.parse_args()
    if args.device.startswith("cuda"):
        torch.cuda.set_per_process_memory_fraction(0.2)
    args.run(args)


if __name__ == "__main__":
    main()
