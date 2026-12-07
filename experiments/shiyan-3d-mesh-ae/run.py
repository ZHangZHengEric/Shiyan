"""Pilot mesh autoencoder with independently decoded vertex and face tokens."""

import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F
import trimesh
from scipy.spatial import cKDTree
from torch import nn

from shiyan.three_d.assets import Asset


def mlp(inputs, outputs, width=128):
    return nn.Sequential(
        nn.Linear(inputs, width),
        nn.SiLU(),
        nn.Linear(width, width),
        nn.SiLU(),
        nn.Linear(width, outputs),
    )


class MeshAutoencoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.vertex_encoder = mlp(3, 3)
        self.vertex_decoder = mlp(3, 3)
        self.face_encoder = mlp(9, 8)
        self.face_decoder = mlp(8, 9)

    def forward(self, vertices, faces):
        corners = vertices[faces]
        center = corners.mean(dim=1, keepdim=True)
        face_input = torch.cat((center, 8 * (corners[:, :2] - center)), dim=1)
        vertex_codes = self.vertex_encoder(vertices)
        face_codes = self.face_encoder(face_input.flatten(1))
        positions = self.vertex_decoder(vertex_codes)
        decoded = self.face_decoder(face_codes).reshape(-1, 3, 3)
        offsets = decoded[:, 1:] / 8
        offsets = torch.cat((offsets, -offsets.sum(dim=1, keepdim=True)), dim=1)
        return positions, decoded[:, :1] + offsets


def load_mesh(path):
    source = Asset(path).mesh
    # Weld coincident positions across input UV and material seams before learning.
    _, first, remap = np.unique(
        source.vertices.round(6), axis=0, return_index=True, return_inverse=True
    )
    vertices = source.vertices[first]
    faces = remap[source.faces]
    mesh = trimesh.Trimesh(vertices, faces, process=False)
    mesh.update_faces(mesh.nondegenerate_faces())
    mesh.remove_unreferenced_vertices()
    return mesh


def tensors(mesh, device):
    return (
        torch.tensor(mesh.vertices, device=device, dtype=torch.float32),
        torch.tensor(mesh.faces, device=device, dtype=torch.long),
    )


def logits(corners, positions):
    distances = torch.cdist(
        corners.reshape(-1, 3), positions, compute_mode="donot_use_mm_for_euclid_dist"
    )
    return -distances.square() / (2 * 0.0015**2)


def train(model, data, optimizer, steps):
    vertices, faces = data
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, steps, eta_min=0.0001
    )
    # Individual triangle samples change every step. Vertex indices are never model inputs.
    for index in range(1, steps + 1):
        sample = faces[torch.randint(len(faces), (256,), device=faces.device)]
        positions, corners = model(vertices, sample)
        vertex_loss = F.mse_loss(positions, vertices)
        corner_loss = F.mse_loss(corners, vertices[sample])
        loss = vertex_loss + corner_loss
        if index > steps // 2:
            # Supervise which decoded vertex each predicted corner should attach to.
            classification = F.cross_entropy(
                logits(corners, positions.detach()), sample.flatten()
            )
            loss = loss + 1e-6 * classification
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        scheduler.step()
        if index in {1, steps // 2, steps} or index % 500 == 0:
            print(
                json.dumps(
                    {
                        "step": index,
                        "vertex_rmse": vertex_loss.detach().sqrt().item(),
                        "corner_rmse": corner_loss.detach().sqrt().item(),
                    }
                ),
                flush=True,
            )


def mesh_stats(mesh):
    edge_counts = np.bincount(mesh.edges_unique_inverse)
    degenerates = ~mesh.nondegenerate_faces()
    return {
        "vertices": len(mesh.vertices),
        "faces": len(mesh.faces),
        "watertight": bool(mesh.is_watertight),
        "winding_consistent": bool(mesh.is_winding_consistent),
        "boundary_edges": int((edge_counts == 1).sum()),
        "nonmanifold_edges": int((edge_counts > 2).sum()),
        "degenerate_faces": int(degenerates.sum()),
        "duplicate_faces": int((~mesh.unique_faces()).sum()),
    }


def surface_points(mesh, seed):
    points, indices = trimesh.sample.sample_surface(mesh, 16000, seed=seed)
    return points, mesh.face_normals[indices]


def geometry_metrics(reference, predicted):
    target_points, target_normals = surface_points(reference, 19)
    points, normals = surface_points(predicted, 23)
    distance, closest = cKDTree(target_points).query(points)
    reverse, _ = cKDTree(points).query(target_points)
    dots = (normals * target_normals[closest]).sum(axis=1).clip(-1, 1)
    self_points, _ = surface_points(reference, 23)
    self_forward = cKDTree(target_points).query(self_points)[0].mean()
    self_reverse = cKDTree(self_points).query(target_points)[0].mean()
    result = {
        "reference_sampling_baseline": float((self_forward + self_reverse) / 2),
        "sampled_symmetric_surface_distance": float(
            (distance.mean() + reverse.mean()) / 2
        ),
        "sampled_normal_error_deg": float(np.degrees(np.arccos(dots)).mean()),
    }
    # Use reference vertices touching the horizontal upper surface, away from its rim.
    vertical_axis = 1  # glTF is Y-up.
    height = reference.vertices[:, vertical_axis]
    top = np.flatnonzero(height >= height.max() - 1e-4)
    leg = np.flatnonzero(height < height.min() + 0.55 * np.ptp(height))
    errors = np.linalg.norm(reference.vertices - predicted.vertices, axis=1)
    result.update(
        {
            "paired_vertex_rmse": float(np.sqrt(np.mean(errors**2))),
            "top_region_vertex_p95": float(np.quantile(errors[top], 0.95)),
            "top_region_height_spread": float(
                np.ptp(predicted.vertices[top, vertical_axis])
            ),
            "reference_top_region_height_spread": float(np.ptp(height[top])),
            "lower_region_vertex_p95": float(np.quantile(errors[leg], 0.95)),
            "top_region_vertex_count": len(top),
        }
    )
    return result


@torch.inference_mode()
def decode(model, vertices, faces):
    first, _ = model(vertices, faces[:1])
    corner_batches = []
    for part in faces.split(256):
        _, corners = model(vertices, part)
        corner_batches.append(logits(corners, first).argmax(dim=1).reshape(-1, 3))
    return first.cpu().numpy(), torch.cat(corner_batches).cpu().numpy()


def evaluate(model, mesh, device, path):
    vertices, faces = tensors(mesh, device)
    positions, indices = decode(model, vertices, faces)
    timings = []
    for _ in range(7):
        start = perf_counter()
        decode(model, vertices, faces)
        timings.append(perf_counter() - start)
    output = trimesh.Trimesh(positions, indices, process=False)
    output.export(path)
    output.export(path.with_suffix(".obj"))
    control = trimesh.Trimesh(positions, mesh.faces, process=False)
    control.export(
        path.with_name(path.stem.replace("-predicted", "-oracle-connectivity") + ".glb")
    )
    return {
        "mesh_autoencode_median_ms": round(1000 * median(timings), 2),
        "reference": mesh_stats(mesh),
        "output": mesh_stats(output),
        "oriented_face_slot_accuracy": float(
            np.all(indices == mesh.faces, axis=1).mean()
        ),
        "geometry": geometry_metrics(mesh, output),
        "oracle_connectivity_control": {
            "topology": mesh_stats(control),
            "geometry": geometry_metrics(mesh, control),
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--held-out", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=7000)
    parser.add_argument("--evaluate-checkpoint", type=Path)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    torch.manual_seed(42)
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.20, device.index)
    args.output.mkdir(parents=True, exist_ok=True)
    inputs = {"train": args.train, "held_out": args.held_out}
    meshes = {name: load_mesh(path) for name, path in inputs.items()}
    print({name: mesh_stats(mesh) for name, mesh in meshes.items()}, flush=True)
    model = MeshAutoencoder().to(device)
    if args.evaluate_checkpoint is None:
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0)
        train(model, tensors(meshes["train"], device), optimizer, args.steps)
    else:
        model.load_state_dict(torch.load(args.evaluate_checkpoint, weights_only=True))
    model.eval()
    if args.evaluate_checkpoint is None:
        torch.save(model.state_dict(), args.output / "model.pt")
    report = {
        "parameters": sum(param.numel() for param in model.parameters()),
        "training_steps_this_run": args.steps
        if args.evaluate_checkpoint is None
        else 0,
        "source_names": {name: path.stem for name, path in inputs.items()},
        "results": {},
    }
    for name, mesh in meshes.items():
        mesh.export(args.output / f"{name}-reference.glb")
        report["results"][name] = evaluate(
            model, mesh, device, args.output / f"{name}-predicted.glb"
        )
    (args.output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
