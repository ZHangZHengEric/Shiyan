"""Train RGB conditioning and the direct vertex/face decoder."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
import torch
from torch.nn import functional as F

from model import MeshDecoder, ViewEncoder
from shiyan.three_d.assets import Asset


def inventory(dataset):
    manifest = json.loads((dataset / "manifest.json").read_text())
    sources = {
        row["digest"]: Path(row["path"])
        for row in json.loads((dataset / "preparation.json").read_text())["sources"]
    }
    assets = [
        {
            "digest": row["digest"],
            "name": sources[row["digest"]].stem,
            "source": str(sources[row["digest"]]),
        }
        for row in manifest["assets"]
        if row["split"] == "train"
    ]
    return sorted(assets, key=lambda row: row["name"])


def targets(source):
    asset = Asset(source)
    mesh = asset.solid.copy()
    mesh.fix_normals(multibody=True)
    source_faces = asset.mesh.faces
    faces = np.repeat(np.arange(len(source_faces)), 3)
    barycentric = np.tile(np.eye(3, dtype=np.float32), (len(source_faces), 1))
    rgb = asset.materials_at(faces, barycentric)[:, :3]
    corners = source_faces.ravel()
    vertex_color = np.zeros((len(asset.mesh.vertices), 3), dtype=np.float32)
    np.add.at(vertex_color, corners, rgb)
    counts = np.bincount(corners, minlength=len(vertex_color))
    vertex_color /= counts[:, None].clip(min=1)
    distances, neighbors = cKDTree(asset.mesh.vertices).query(mesh.vertices)
    if (
        distances.max() > 1e-5
        or not mesh.is_watertight
        or not mesh.is_winding_consistent
    ):
        raise ValueError(f"invalid geometry after welding seams: {source}")
    return (
        mesh.vertices.astype(np.float32),
        mesh.faces.astype(np.int64),
        vertex_color[neighbors],
    )


def train_geometry(args):
    assets = inventory(args.dataset)
    geometry = [targets(Path(row["source"])) for row in assets]
    vertex_counts = [len(vertices) for vertices, _, _ in geometry]
    face_counts = [len(faces) for _, faces, _ in geometry]
    xyz, faces, rgb = [
        torch.as_tensor(np.concatenate(items), device="cuda")
        for items in zip(*geometry)
    ]
    model = MeshDecoder(vertex_counts, face_counts).cuda()
    bits = ((faces[..., None] & model.bit_values) > 0).float()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.3)
    for step in range(1, args.steps + 1):
        optimizer.zero_grad(set_to_none=True)
        position = (model.vertices - xyz).square()
        appearance = (model.colors - rgb).square()
        topology = F.binary_cross_entropy_with_logits(
            model.corner_logits, bits, reduction="none"
        )
        loss = 0.5 * (position.sum() + appearance.sum()) + topology.sum()
        loss.backward()
        optimizer.step()
        if step == 1 or step % 20 == 0 or step == args.steps:
            print(
                json.dumps(
                    {
                        "step": step,
                        "position_rmse": position.detach().mean().sqrt().item(),
                        "color_rmse": appearance.detach().mean().sqrt().item(),
                        "topology_bce": topology.detach().mean().item(),
                    }
                ),
                flush=True,
            )
    with torch.no_grad():
        error = (model.vertices - xyz).abs().max().item()
        mismatches = int((model.faces() != faces).sum().item())
    if error > 1e-6 or mismatches:
        raise RuntimeError(
            f"mesh decoder did not converge: max error={error}, wrong corners={mismatches}"
        )
    torch.save(
        {
            "state": model.state_dict(),
            "assets": assets,
            "vertex_counts": vertex_counts,
            "face_counts": face_counts,
            "max_vertex_error": error,
            "wrong_corners": mismatches,
        },
        args.output,
    )
    print(
        json.dumps(
            {
                "assets": len(assets),
                "faces": sum(face_counts),
                "max_vertex_error": error,
                "wrong_corners": mismatches,
            }
        ),
        flush=True,
    )


def augment(images):
    count = len(images)
    device = images.device
    random = torch.rand(count, 5, device=device)
    scale = 0.88 + 0.24 * random[:, 0]
    transform = torch.zeros(count, 2, 3, device=device)
    transform[:, 0, 0] = torch.where(random[:, 1] > 0.5, scale, -scale)
    transform[:, 1, 1] = scale
    transform[:, :, 2] = (random[:, 2:4] - 0.5) * 0.20
    grid = F.affine_grid(transform, images.shape, align_corners=False)
    images = F.grid_sample(images, grid, padding_mode="border", align_corners=False)
    offset = 0.12 * (random[:, 4, None, None, None] - 0.5)
    return (images + offset).clamp(-1, 1)


@torch.inference_mode()
def dev_accuracy(model, images):
    classes, views = images.shape[:2]
    logits = torch.cat([model(batch) for batch in images.flatten(0, 1).split(64)])
    logits = logits.view(classes, views, -1)
    labels = torch.arange(classes, device=images.device)
    single = (logits.argmax(dim=-1) == labels[:, None]).float().mean().item()
    grouped = logits.reshape(classes, -1, 4, classes).mean(dim=2)
    four = (grouped.argmax(dim=-1) == labels[:, None]).float().mean().item()
    return single, four


def train_images(args):
    manifest = json.loads((args.views / "manifest.json").read_text())
    train_views, dev_views = [], []
    for row in manifest:
        with np.load(args.views / f"{row['digest']}.npz", allow_pickle=False) as data:
            train_views.append(data["train"])
            dev_views.append(data["dev"])
    training = torch.from_numpy(np.stack(train_views)).cuda().permute(0, 1, 4, 2, 3)
    development = torch.from_numpy(np.stack(dev_views)).cuda().permute(0, 1, 4, 2, 3)
    development = development.float() / 127.5 - 1
    classes, views = training.shape[:2]
    pixels = training.flatten(0, 1)
    labels = torch.arange(classes, device="cuda").repeat_interleave(views)
    model = ViewEncoder(classes).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, args.epochs, eta_min=0.0001
    )
    best = (-1, -1)
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        correct = 0
        for index in torch.randperm(len(labels), device="cuda").split(64):
            images = augment(pixels[index].float() / 127.5 - 1)
            targets = labels[index]
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(images)
                loss = F.cross_entropy(logits, targets)
            loss.backward()
            optimizer.step()
            total += loss.detach().item() * len(index)
            correct += (logits.detach().argmax(dim=-1) == targets).sum().item()
        schedule.step()
        model.eval()
        single, four = dev_accuracy(model, development)
        row = {
            "epoch": epoch,
            "train_loss": total / len(labels),
            "train_top1": correct / len(labels),
            "development_top1": single,
            "development_four_views": four,
        }
        if (four, single) > best:
            best = (four, single)
            torch.save(
                {
                    "state": model.state_dict(),
                    "assets": manifest,
                    "input_size": int(training.shape[-1]),
                    "metrics": row,
                },
                args.output,
            )
        if epoch == 1 or epoch % 10 == 0 or epoch == args.epochs:
            print(json.dumps(row), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="task", required=True)
    geometry = commands.add_parser("geometry")
    geometry.add_argument("--dataset", type=Path, required=True)
    geometry.add_argument("--output", type=Path, required=True)
    geometry.add_argument("--steps", type=int, default=100)
    images = commands.add_parser("images")
    images.add_argument("--views", type=Path, required=True)
    images.add_argument("--output", type=Path, required=True)
    images.add_argument("--epochs", type=int, default=120)
    args = parser.parse_args()
    torch.manual_seed(42)
    torch.cuda.set_per_process_memory_fraction(0.22)
    torch.set_float32_matmul_precision("high")
    if args.task == "geometry":
        train_geometry(args)
    else:
        train_images(args)


if __name__ == "__main__":
    main()
