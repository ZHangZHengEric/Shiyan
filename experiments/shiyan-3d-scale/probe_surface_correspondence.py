"""Test whether RGB patch descriptors preserve cross-view surface correspondence."""

import argparse
import json
from itertools import combinations
from pathlib import Path

import evaluate
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import Dinov2Model

from diagnose_view_spread import cached_assets
from photo_correspondence import correspondence_loss
from prepare_visible_material_targets import visible_material_targets
from prepare_surface_maps import view_rays
from pretrained_rgb_geometry import dino_patch_features
from shape_codec import image_encoder_from_checkpoint
from shiyan.three_d.assets import Asset
from shiyan.three_d.camera import camera_origins, camera_targets
from shiyan.three_d.data import file_digest, image_tensor, write_json


VIEWS = 3
BOUNDARIES = (0, 30, 60, 90, 120, 181)
NAMES = ("native_frozen", "dinov2_frozen", "dinov2_trained")
MEASURES = ("eligible", "top1", "top5", "mutual", "mutual_correct")


class SurfaceTraining(Dataset):
    def __init__(self, dataset, targets):
        self.dataset = dataset
        manifest = dataset / "manifest.json"
        self.rows = [
            row
            for row in json.loads(manifest.read_text())["assets"]
            if row["split"] == "train"
        ]
        with np.load(targets, allow_pickle=False) as archive:
            if not (
                archive["manifest_sha256"].item() == file_digest(manifest)
                and archive["train_only"].item()
                and archive["paired_visible_rays"].item()
                and archive["patch_grid"].item() == 16
            ):
                raise ValueError(
                    "use this dataset's train-only 16x16 paired surface maps"
                )
            ids = archive["digests"].tolist()
            if len(ids) != len(set(ids)) or set(ids) != {
                row["digest"] for row in self.rows
            }:
                raise ValueError("training asset lists differ")
            lookup = {digest: i for i, digest in enumerate(ids)}
            self.offsets = [lookup[row["digest"]] for row in self.rows]
            self.maps = archive["maps"]
            self.views = archive["view_indices"]
        if self.maps.shape != (*self.views.shape, 4, 16, 16):
            raise ValueError("surface map shape does not match the view roster")
        self.epoch = 0

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        asset = self.rows[index]
        row = self.offsets[index]
        slots = np.random.default_rng([4039, self.epoch, index]).choice(
            len(self.views[row]), VIEWS, replace=False
        )
        with np.load(self.dataset / asset["file"], allow_pickle=False) as cache:
            images = torch.stack(
                [
                    image_tensor(image)
                    for image in cache["images"][self.views[row, slots]]
                ]
            )
        return images, torch.as_tensor(self.maps[row, slots], dtype=torch.float32)


def held_out_surfaces(dataset, cache_folder, include_rays=False):
    manifest = json.loads((dataset / "manifest.json").read_text())
    size = manifest["image_size"]
    sources = {
        Path(row["path"]).stem: Path(row["path"])
        for row in json.loads((dataset / "preparation.json").read_text())["sources"]
    }
    jobs = list(cached_assets(dataset, "val", cache_folder))
    if len(jobs) != 50 or not all(path.is_file() for _, path in jobs):
        raise ValueError("expected the complete set of 50 held-out render packs")
    for name, cache in jobs:
        _, _, _, _, _, (photos, _, dimensions, cameras) = evaluate.read_reference(cache)
        asset = Asset(sources[name])
        labels = np.stack(
            [
                visible_material_targets(asset, dims, camera, size, 16)[0]
                for dims, camera in zip(dimensions, cameras, strict=True)
            ]
        )
        directions = F.normalize(
            camera_origins(
                camera_targets(torch.from_numpy(cameras), torch.from_numpy(dimensions))
            ),
            dim=-1,
        )
        rays = None
        if include_rays:
            origins, grid = [], []
            for dims, camera in zip(dimensions, cameras, strict=True):
                origin, _, valid_rays, indices = view_rays(dims, camera, size, 16)
                padded = np.zeros((256, 3), dtype=np.float32)
                padded[indices] = valid_rays
                origins.append(origin)
                grid.append(padded)
            rays = (
                torch.from_numpy(np.asarray(origins, dtype=np.float32)),
                F.normalize(torch.from_numpy(np.asarray(grid)), dim=-1),
                torch.from_numpy(cameras),
            )
        yield (
            name,
            torch.stack([image_tensor(im) for im in photos]),
            torch.as_tensor(labels, dtype=torch.float32),
            directions,
            rays,
        )


def triangulate_pairs(origin, rays, other_origin, other_rays):
    baseline = other_origin - origin
    cos = (rays * other_rays).sum(-1)
    determinant = 1 - cos.square()
    first, second = rays @ baseline, other_rays @ baseline
    safe = determinant.clamp_min(1e-6)
    depth = (first - cos * second) / safe
    other_depth = (cos * first - second) / safe
    point = origin + depth[:, None] * rays
    other_point = other_origin + other_depth[:, None] * other_rays
    midpoint = (point + other_point) * 0.5
    usable = (
        (depth > 0)
        & (other_depth > 0)
        & (determinant >= 0.025)
        & ((point - other_point).norm(dim=-1) <= 0.035)
        & (midpoint.abs().amax(dim=-1) <= 0.85)
    )
    return midpoint, usable


def triangulation_counts(origin, rays, other_origin, other_rays, reference):
    midpoint, usable = triangulate_pairs(origin, rays, other_origin, other_rays)
    accurate = usable & ((midpoint - reference).norm(dim=-1) <= 0.065)
    return usable.sum(), accurate.sum()


def match_counts(similarity, distances, allowed, candidates=None, ray_geometry=None):
    eligible = (allowed & (distances <= 0.065)).any(dim=1)
    if candidates is not None:
        allowed = allowed & candidates
    masked = similarity.masked_fill(~allowed, -torch.inf)
    ranked = masked.topk(5, dim=-1).indices
    selected_distances = distances.gather(1, ranked)
    selected_visible = allowed.gather(1, ranked)
    good = selected_visible & (selected_distances <= 0.065)
    reverse = masked.argmax(dim=0)
    nearest = ranked[:, 0]
    mutual = selected_visible[:, 0] & (
        reverse[nearest] == torch.arange(len(nearest), device=nearest.device)
    )
    counts = (
        eligible.sum(),
        (good[:, 0] & eligible).sum(),
        (good.any(dim=1) & eligible).sum(),
        mutual.sum(),
        (mutual & good[:, 0]).sum(),
    )
    if ray_geometry is not None:
        origin, rays, other_origin, other_rays, reference = ray_geometry
        counts += triangulation_counts(
            origin,
            rays[mutual],
            other_origin,
            other_rays[nearest[mutual]],
            reference[mutual],
        )
    return torch.stack(counts)


def epipolar_candidates(first, second, baseline):
    plane_a = F.normalize(torch.linalg.cross(first, baseline.expand_as(first)), dim=-1)
    plane_b = F.normalize(
        torch.linalg.cross(second, baseline.expand_as(second)), dim=-1
    )
    # Allow enough angular error for the centers of two 16x16 patches.
    return ((plane_a @ second.T).abs() <= 0.045) & ((first @ plane_b.T).abs() <= 0.045)


@torch.inference_mode()
def assess(encoder, dino, projection, dataset, reference_cache, device, epipolar):
    rows = []
    pairs = list(combinations(range(8), 2))
    for name, images, targets, directions, rays in held_out_surfaces(
        dataset, reference_cache, include_rays=epipolar
    ):
        images, targets = (
            images.to(device),
            targets.flatten(2).transpose(1, 2).to(device),
        )
        large = dino_patch_features(dino, images)
        features = (encoder.encoder[:-2](images), large, projection(large))
        features = [F.normalize(f.flatten(2).transpose(1, 2), dim=-1) for f in features]
        if epipolar:
            origins, grid = (tensor.to(device) for tensor in rays[:2])
        counts = torch.zeros(
            len(NAMES) + 2 * epipolar,
            len(BOUNDARIES) - 1,
            len(MEASURES) + 2 * epipolar,
            dtype=torch.long,
            device=device,
        )
        for a, b in pairs:
            angle = float((directions[a] @ directions[b]).clamp(-1, 1).acos().rad2deg())
            bucket = int(np.searchsorted(BOUNDARIES[1:], angle, side="right"))
            one, two = targets[a], targets[b]
            distances = torch.cdist(one[:, :3], two[:, :3])
            visible = (one[:, 3, None] > 0.5) & (two[None, :, 3] > 0.5)
            forward = reverse = None
            if epipolar:
                forward = (origins[a], grid[a], origins[b], grid[b], one[:, :3])
                reverse = (origins[b], grid[b], origins[a], grid[a], two[:, :3])
            for i, descriptors in enumerate(features):
                similarity = descriptors[a] @ descriptors[b].T
                counts[i, bucket] += match_counts(
                    similarity, distances, visible, ray_geometry=forward
                )
                counts[i, bucket] += match_counts(
                    similarity.T, distances.T, visible.T, ray_geometry=reverse
                )
            if epipolar:
                candidates = epipolar_candidates(
                    grid[a], grid[b], origins[b] - origins[a]
                )
                for i, descriptors in enumerate(features[1:], start=len(NAMES)):
                    similarity = descriptors[a] @ descriptors[b].T
                    counts[i, bucket] += match_counts(
                        similarity, distances, visible, candidates, forward
                    )
                    counts[i, bucket] += match_counts(
                        similarity.T, distances.T, visible.T, candidates.T, reverse
                    )
        rows.append({"asset": name, "counts": counts.tolist()})
        if len(rows) % 10 == 0:
            print(json.dumps({"held_out_assets": len(rows)}), flush=True)
    return rows


def rates(counts):
    normalizers = np.maximum(counts[..., (0, 0, 3)], 1)
    return counts[..., (1, 2, 4)] / normalizers


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset", "geometry", "dino", "reference-cache", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--targets", type=Path)
    mode.add_argument("--projection-checkpoint", type=Path)
    parser.add_argument("--reference-epipolar", action="store_true")
    parser.add_argument("--epochs", type=int, default=6)
    args = parser.parse_args()
    if (
        args.output.exists()
        or args.output.with_suffix(".pt").exists()
        or args.epochs < 1
    ):
        parser.error("use a new output path and positive epochs")
    device = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(0.18)
    torch.manual_seed(5293)
    dino_digest = file_digest(args.dino / "model.safetensors")
    checkpoint = torch.load(args.geometry, map_location="cpu", weights_only=True)
    encoder = (
        image_encoder_from_checkpoint(checkpoint)
        .to(device)
        .eval()
        .requires_grad_(False)
    )
    encoder.load_state_dict(checkpoint["encoder"])
    dino = (
        Dinov2Model.from_pretrained(args.dino, local_files_only=True)
        .to(device)
        .eval()
        .requires_grad_(False)
    )
    projection = nn.Conv2d(384, 96, 1, bias=False).to(device)
    if args.projection_checkpoint is None:
        dataset = SurfaceTraining(args.dataset, args.targets)
        train_projection(projection, dino, dataset, args.epochs, device)
        training_assets = len(dataset)
    else:
        saved = torch.load(
            args.projection_checkpoint, map_location="cpu", weights_only=True
        )
        if dino_digest != saved["dino_weights_sha256"]:
            raise ValueError("projection checkpoint expects different DINO weights")
        projection.load_state_dict({"weight": saved["weight"]})
        training_assets = saved.get("training_assets")
    rows = assess(
        encoder,
        dino,
        projection,
        args.dataset,
        args.reference_cache,
        device,
        args.reference_epipolar,
    )
    report(args.output, rows, training_assets, args.reference_epipolar)
    if args.projection_checkpoint is None:
        torch.save(
            {
                "weight": projection.weight.detach().cpu(),
                "dino_weights_sha256": dino_digest,
                "training_assets": training_assets,
            },
            args.output.with_suffix(".pt"),
        )


def train_projection(projection, dino, dataset, epochs, device):
    optimizer = torch.optim.AdamW(projection.parameters(), lr=0.0006)
    for epoch in range(epochs):
        dataset.epoch = epoch
        loader = DataLoader(
            dataset,
            batch_size=5,
            shuffle=True,
            num_workers=4,
            generator=torch.Generator().manual_seed(31771 + epoch),
        )
        total = torch.zeros((), device=device)
        for photos, labels in loader:
            photos, labels = photos.to(device), labels.to(device)
            present = torch.ones(photos.shape[:2], dtype=torch.bool, device=device)
            features = dino_patch_features(dino, photos.flatten(0, 1))
            optimizer.zero_grad(set_to_none=True)
            loss = correspondence_loss(projection(features), labels, present)
            loss.backward()
            optimizer.step()
            total += loss.detach() * len(photos)
        print(
            json.dumps({"epoch": epoch + 1, "loss": float(total / len(dataset))}),
            flush=True,
        )


def report(output, rows, training_assets, epipolar):
    names = NAMES + (
        ("dinov2_frozen_epipolar", "dinov2_trained_epipolar") if epipolar else ()
    )
    count = np.asarray([r["counts"] for r in rows])
    pooled = count.sum(axis=0).sum(axis=-2)
    draws = np.random.default_rng(59901).integers(len(rows), size=(4000, len(rows)))
    simulated = rates(count[draws].sum(axis=1).sum(axis=-2))
    result = {
        "training_assets": training_assets,
        "held_out_assets": len(rows),
        "pairs_per_asset": 28,
        "methods": names,
        "angle_boundaries": BOUNDARIES,
        "measures": MEASURES
        + (("triangulated", "triangulated_accurate") if epipolar else ()),
        "score_names": ["top1_recall", "top5_recall", "mutual_precision"],
        "pooled_rates": dict(zip(names, rates(pooled).tolist(), strict=True)),
        "by_angle_rates": rates(count.sum(axis=0)).tolist(),
        "paired_trained_minus_frozen_dino_95pct": np.quantile(
            simulated[:, 2] - simulated[:, 1], (0.025, 0.975), axis=0
        ).T.tolist(),
        "counts": pooled.tolist(),
        "uses_reference_foreground_and_surface_for_scoring": True,
        "uses_reference_cameras_for_epipolar_filter": epipolar,
        "rows": rows,
    }
    if epipolar:
        result["triangulated_precision_at_0_065"] = dict(
            zip(names, (pooled[:, 6] / pooled[:, 5].clip(min=1)).tolist(), strict=True)
        )
        result["paired_epipolar_vs_trained_95pct"] = np.quantile(
            simulated[:, 4] - simulated[:, 2], (0.025, 0.975), axis=0
        ).T.tolist()
    write_json(output, result)


if __name__ == "__main__":
    main()
