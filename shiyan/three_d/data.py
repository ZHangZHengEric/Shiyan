"""Prepare GLB assets and sample deterministic image/text training batches."""

from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
import os
from pathlib import Path
import struct

import numpy as np
from PIL import Image, ImageOps
import torch
from torch.utils.data import Dataset

from .assets import Asset
from .camera import camera_targets
from . import IMAGE_PADDING_VALUE
from .model import text_tokens


MODES = ("image", "text", "both")
DATA_VERSION = 1


def atomic_write(path: Path, data: bytes):
    temporary = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    try:
        temporary.write_bytes(data)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def write_json(path, data):
    atomic_write(
        path, (json.dumps(data, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    )


def file_digest(path):
    with path.open("rb") as stream:
        digest = sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_sources(path, validation_fraction, seed):
    records = []
    for line_number, line in enumerate(
        path.read_text(encoding="utf-8").splitlines(), 1
    ):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            asset = (path.parent / row["glb"]).resolve(strict=True)
            if asset.suffix.lower() != ".glb" or not asset.is_file():
                raise ValueError("glb must point to a GLB file")
            captions = row.get("captions", row.get("text", []))
            if isinstance(captions, str):
                captions = [captions]
            if not isinstance(captions, list) or any(
                not isinstance(caption, str) for caption in captions
            ):
                raise ValueError("captions must be a string or a list of strings")
            digest = file_digest(asset)
            group = row.get("group", digest)
            if not isinstance(group, str) or not group:
                raise ValueError("group must be a nonempty string")
            split = row.get("split")
            if split not in (None, "train", "val"):
                raise ValueError("split must be train or val")
            records.append(
                {
                    "path": str(asset),
                    "digest": digest,
                    "group": group,
                    "split": split,
                    "captions": list(
                        dict.fromkeys(
                            caption.strip() for caption in captions if caption.strip()
                        )
                    ),
                }
            )
        except (OSError, ValueError, KeyError, TypeError) as error:
            raise ValueError(f"{path}:{line_number}: {error}") from error
    if not records:
        raise ValueError("source manifest contains no GLB assets")
    by_digest = {}
    for record in records:
        digest = record["digest"]
        if digest in by_digest:
            previous = by_digest[digest]
            if (
                record["group"] != previous["group"]
                or record["split"] != previous["split"]
            ):
                raise ValueError("identical GLBs must use the same group and split")
            previous["captions"] = list(
                dict.fromkeys(previous["captions"] + record["captions"])
            )
        else:
            by_digest[digest] = record
    records = list(by_digest.values())

    if any(row["split"] is not None for row in records):
        if any(row["split"] is None for row in records):
            raise ValueError(
                "declare a split for every asset or omit it for every asset"
            )
    else:
        groups = sorted({row["group"] for row in records})
        np.random.default_rng(seed).shuffle(groups)
        count = min(len(groups) - 1, max(1, round(len(groups) * validation_fraction)))
        validation = set(groups[:count]) if validation_fraction else set()
        for row in records:
            row["split"] = "val" if row["group"] in validation else "train"

    group_splits = {}
    for record in records:
        previous = group_splits.setdefault(record["group"], record["split"])
        if previous != record["split"]:
            raise ValueError(
                f"asset group {record['group']!r} crosses the training/validation split"
            )
    if "train" not in group_splits.values():
        raise ValueError("the source manifest needs at least one training asset")
    return records


DEFAULT_VIEW_ELEVATION_RANGE = (-0.18, 0.65)


def balance_first_view(views, elevations, angle_band):
    low, high = DEFAULT_VIEW_ELEVATION_RANGE
    selected = elevations[views]
    bands = (selected >= low).astype(np.int8) + (selected > high)
    candidates = np.flatnonzero(bands == angle_band)
    if len(candidates):
        chosen = candidates[0]
        views[[0, chosen]] = views[[chosen, 0]]
    return views


def spread_view_prefixes(views, cameras):
    """Keep the first photo and greedily spread the remaining camera directions."""
    if len(views) < 2:
        return views
    azimuth, elevation = cameras[:, :2].T
    cos_elevation = np.cos(elevation)
    directions = np.column_stack(
        (
            np.cos(azimuth) * cos_elevation,
            np.sin(azimuth) * cos_elevation,
            np.sin(elevation),
        )
    )
    # A separate deterministic pool limits the spread without altering sampling of labels.
    pool_rng = np.random.default_rng(views)
    pool = np.union1d(
        views, pool_rng.choice(len(cameras), size=min(16, len(cameras)), replace=False)
    )
    rays = directions[pool]
    selected = np.empty_like(views)
    selected[0] = views[0]
    closest = rays @ directions[views[0]]
    closest[pool == selected[0]] = np.inf
    for slot in range(1, len(selected)):
        next_view = closest.argmin()
        selected[slot] = pool[next_view]
        np.maximum(closest, rays @ rays[next_view], out=closest)
        closest[next_view] = np.inf
    return selected


def cover_view_prefixes(
    views, cameras, seed, view_epoch, index, *, disjoint_groups=False
):
    """Cycle resampled primary photos, with a rotation of pair baselines."""
    pool = len(cameras)
    visit = max(0, (view_epoch - 1) // 2)
    visits_per_cycle = pool // len(views) if disjoint_groups else pool
    cycle, offset = divmod(visit, visits_per_cycle)
    permutation = np.random.default_rng([seed, index, cycle, 133]).permutation(pool)
    if disjoint_groups:
        start = offset * len(views)
        permutation = permutation[start : start + len(views)]
        offset = 0
    primary = permutation[offset]
    selected = [primary]
    rest = permutation[permutation != primary]
    rng = np.random.default_rng([seed, index, visit, 139])
    if len(views) > 1:
        azimuth, elevation = cameras[:, :2].T
        similarity = np.cos(azimuth - azimuth[primary]) * np.cos(elevation) * np.cos(
            elevation[primary]
        ) + np.sin(elevation) * np.sin(elevation[primary])
        ranked = rest[np.argsort(-similarity[rest], kind="stable")]
        bands = np.array_split(ranked, min(3, len(ranked)))
        second = rng.choice(bands[(visit + index) % len(bands)])
        selected.append(second)
        rest = rest[rest != second]
    selected.extend(rng.choice(rest, size=len(views) - len(selected), replace=False))
    return np.asarray(selected, dtype=views.dtype)


def render_views(
    asset,
    rng,
    image_size,
    views,
    render_min_size,
    vary_camera,
    vary_aspect,
    *,
    elevation_range=DEFAULT_VIEW_ELEVATION_RANGE,
    include_lights=False,
):
    azimuth = (np.arange(views) + rng.uniform(0, 1)) * (2 * np.pi / views)
    elevations = rng.uniform(*elevation_range, size=views)
    sizes = (
        np.full(views, image_size)
        if render_min_size == image_size
        else rng.integers(render_min_size, image_size + 1, size=views)
    )
    distances = (
        rng.uniform(2.4, 3.2, size=views) if vary_camera else np.full(views, 2.7)
    )
    look_at = (
        rng.uniform(-0.08, 0.08, size=(views, 3))
        if vary_camera
        else np.zeros((views, 3))
    )
    if vary_camera:
        azimuth += rng.uniform(-0.45, 0.45, size=views) * (2 * np.pi / views)
    dimensions = np.column_stack((sizes, sizes))
    if vary_aspect:
        ratios = np.array([(1, 1), (4, 3), (3, 4), (16, 9), (9, 16)])
        # Cover portrait, landscape and square, even with a small view pool.
        ratios = ratios[np.resize(rng.permutation(len(ratios)), views)]
        dimensions = np.rint(
            sizes[:, None] * ratios / ratios.max(axis=1, keepdims=True)
        ).astype(int)
    images, lights = [], []
    lighting_options = {"return_lighting": True} if include_lights else {}
    for (width, height), yaw, pitch, distance, target in zip(
        dimensions, azimuth, elevations, distances, look_at
    ):
        rendered = asset.render(
            width,
            yaw,
            pitch,
            rng,
            distance=distance,
            target=target,
            height=height,
            **lighting_options,
        )
        if include_lights:
            image, light = rendered
            lights.append(light)
        else:
            image = rendered
        images.append(np.asarray(fit_image(Image.fromarray(image), image_size)))
    cameras = np.column_stack((azimuth, elevations, distances, look_at))
    result = (np.stack(images), sizes, dimensions, cameras)
    return (*result, np.stack(lights)) if include_lights else result


def prepare_asset(task):
    (
        record,
        directory,
        image_size,
        views,
        points,
        seed,
        render_min_size,
        vary_camera,
        vary_aspect,
    ) = task
    relative = f"assets/{record['digest']}.npz"
    output = directory / relative
    if output.is_file():
        return relative, None
    rng = np.random.default_rng([seed, int(record["digest"][:8], 16)])
    try:
        asset = Asset(Path(record["path"]))
        targets = asset.targets(points, rng)
        images, sizes, dimensions, cameras = render_views(
            asset, rng, image_size, views, render_min_size, vary_camera, vary_aspect
        )
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        IndexError,
        RuntimeError,
        AssertionError,
        struct.error,
    ) as error:
        return relative, f"{type(error).__name__}: {error}"
    temporary = output.with_suffix(f".{os.getpid()}.tmp")
    try:
        with temporary.open("wb") as stream:
            np.savez_compressed(
                stream,
                images=images,
                view_sizes=sizes,
                view_dimensions=dimensions,
                view_cameras=cameras,
                **targets,
            )
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)
    return relative, None


def prepare_dataset(
    source,
    output,
    image_size,
    views,
    points,
    validation_fraction,
    seed,
    workers,
    skip_invalid,
    *,
    render_min_size=None,
    vary_camera=False,
    vary_aspect=False,
):
    render_min_size = image_size if render_min_size is None else render_min_size
    if (
        image_size < 8
        or views < 1
        or points < 8
        or workers < 0
        or seed < 0
        or not 0 <= validation_fraction < 1
    ):
        raise ValueError(
            "invalid image size, view count, point count, worker count, seed or validation fraction"
        )
    if not 8 <= render_min_size <= image_size:
        raise ValueError("render_min_size must be between 8 and image_size")
    records = read_sources(source, validation_fraction, seed)
    plan = {
        "version": DATA_VERSION,
        "image_size": image_size,
        "views": views,
        "points": points,
        "seed": seed,
        "sources": records,
    }
    if render_min_size != image_size or vary_camera:
        plan.update(render_min_size=render_min_size, vary_camera=vary_camera)
    if vary_aspect:
        plan["vary_aspect"] = True
    output.mkdir(parents=True, exist_ok=True)
    plan_path = output / "preparation.json"
    if plan_path.exists() and json.loads(plan_path.read_text(encoding="utf-8")) != plan:
        raise ValueError(
            "preparation settings or source manifest changed. Use a new output directory"
        )
    (output / "assets").mkdir(exist_ok=True)
    write_json(plan_path, plan)
    tasks = [
        (
            record,
            output,
            image_size,
            views,
            points,
            seed,
            render_min_size,
            vary_camera,
            vary_aspect,
        )
        for record in records
    ]
    if workers:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            results = list(executor.map(prepare_asset, tasks))
    else:
        results = list(map(prepare_asset, tasks))

    prepared, rejected = [], []
    for record, (relative, error) in zip(records, results):
        if error:
            rejected.append(
                {"path": record["path"], "error": error, "split": record["split"]}
            )
        else:
            prepared.append(
                {key: record[key] for key in ("digest", "group", "split", "captions")}
                | {"file": relative}
            )
    write_json(output / "rejected.json", rejected)
    if rejected and not skip_invalid:
        raise ValueError(
            f"{len(rejected)} assets failed. See {output / 'rejected.json'}"
        )
    if not any(row["split"] == "train" for row in prepared):
        raise ValueError("no training assets were prepared")
    write_json(
        output / "manifest.json",
        {
            "version": DATA_VERSION,
            "image_size": image_size,
            "views": views,
            "points": points,
            "assets": prepared,
            **{
                key: plan[key]
                for key in ("render_min_size", "vary_camera", "vary_aspect")
                if key in plan
            },
        },
    )
    return len(prepared), len(rejected)


def image_tensor(image: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(image.copy()).permute(2, 0, 1).float() / 127.5 - 1


def pad_image(image: Image.Image, size: int) -> Image.Image:
    canvas = Image.new("RGB", (size, size), (IMAGE_PADDING_VALUE,) * 3)
    canvas.paste(image, ((size - image.width) // 2, (size - image.height) // 2))
    return canvas


def fit_image(image: Image.Image, size: int) -> Image.Image:
    if image.size == (size, size):
        return image
    scale = size / max(image.size)
    dimensions = tuple(max(1, round(length * scale)) for length in image.size)
    content = image.resize(dimensions, Image.Resampling.BILINEAR)
    return pad_image(content, size)


def read_image(path: Path, size: int) -> torch.Tensor:
    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source).convert("RGBA")
        background = Image.new("RGBA", image.size, (150, 150, 150, 255))
        image = Image.alpha_composite(background, image).convert("RGB")
        return image_tensor(np.asarray(fit_image(image, size)))


class TrainingDataset(Dataset):
    def __init__(
        self,
        path,
        split,
        config,
        max_views,
        sample_points,
        modes,
        seed,
        samples_per_asset=1,
        geometry_anchors=None,
        use_silhouettes=False,
        single_view_probability=None,
        depth_targets=None,
        view_count_cycle=None,
        surface_map_targets=None,
        surface_bracket_targets=None,
        photo_albedo_targets=None,
        include_view_cameras=False,
        balance_prefix_elevation=False,
        spread_resampled_views=False,
        cover_resampled_prefixes=False,
        cover_resampled_groups=False,
        include_view_indices=False,
    ):
        self.path = path
        manifest_path = path / "manifest.json"
        self.manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (
            self.manifest["version"] != DATA_VERSION
            or self.manifest["image_size"] != config.image_size
        ):
            raise ValueError(
                "prepared dataset format or image size does not match the model"
            )
        if (
            not 1 <= max_views <= self.manifest["views"]
            or not 1 <= sample_points <= self.manifest["points"]
        ):
            raise ValueError("training views and points must fit the prepared dataset")
        self.records = [
            (row, mode)
            for row in self.manifest["assets"]
            if row["split"] == split
            for mode in modes
            if mode == "image" or row["captions"]
        ]
        self.config = config
        self.include_view_cameras = include_view_cameras
        self.balance_prefix_elevation = balance_prefix_elevation
        self.spread_resampled_views = spread_resampled_views
        self.cover_resampled_prefixes = cover_resampled_prefixes
        self.cover_resampled_groups = cover_resampled_groups
        self.include_view_indices = include_view_indices
        self.max_views = max_views
        self.single_view_probability = single_view_probability
        self.view_count_cycle = tuple(view_count_cycle or ())
        if self.view_count_cycle and (
            single_view_probability is not None
            or any(not 1 <= count <= max_views for count in self.view_count_cycle)
        ):
            raise ValueError(
                "a view-count cycle must fit max_views and use no probability"
            )
        self.sample_points = sample_points
        self.seed = seed
        if samples_per_asset < 1:
            raise ValueError("samples_per_asset must be positive")
        self.samples_per_asset = samples_per_asset
        self.epoch = 0
        self.fixed_view_epoch = None
        self.anchor_points = None
        self.anchor_labels = {}
        self.silhouette_rays = {}
        self.depth_targets = {}
        self.photo_albedo = {}
        if photo_albedo_targets is not None:
            with np.load(photo_albedo_targets, allow_pickle=False) as data:
                if data["manifest_sha256"].item() != file_digest(manifest_path):
                    raise ValueError(
                        "photo albedo targets do not match the prepared dataset"
                    )
                colors, digests = data["albedo"], data["digests"].tolist()
                patch_grid = data["patch_grid"].item()
            if (
                colors.shape != (len(digests), self.manifest["views"], patch_grid**2, 4)
                or len(set(digests)) != len(digests)
                or not np.isfinite(colors).all()
                or (colors < 0).any()
                or (colors > 1).any()
            ):
                raise ValueError("invalid photo albedo targets")
            self.photo_albedo = dict(zip(digests, colors, strict=True))
            if any(row["digest"] not in self.photo_albedo for row, _ in self.records):
                raise ValueError("photo albedo targets are missing a prepared asset")
        self.surface_maps = {}
        self.surface_brackets = {}
        if surface_bracket_targets is not None:
            with np.load(surface_bracket_targets, allow_pickle=False) as data:
                digests = data["digests"].tolist()
                points, sdf = data["points"], data["sdf"]
            if (
                points.ndim != 4
                or points.shape[0] != len(digests)
                or not points.shape[1]
                or points.shape[-2:] != (3, 3)
                or sdf.shape != points.shape[:-1]
                or len(set(digests)) != len(digests)
                or not np.isfinite(points).all()
                or not np.isfinite(sdf).all()
                or (sdf[..., 0] != 0).any()
            ):
                raise ValueError("invalid surface bracket targets")
            self.surface_brackets = {
                digest: (xyz, distance)
                for digest, xyz, distance in zip(digests, points, sdf, strict=True)
            }
            if any(
                row["digest"] not in self.surface_brackets for row, _ in self.records
            ):
                raise ValueError("surface brackets are missing a prepared asset")
        if surface_map_targets is not None:
            side = config.image_size // 16
            with np.load(surface_map_targets, allow_pickle=False) as data:
                if data["manifest_sha256"].item() != file_digest(manifest_path):
                    raise ValueError("surface maps do not match the prepared dataset")
                maps, digests = data["maps"], data["digests"].tolist()
                if (
                    "target_format" in data
                    and data["target_format"].item() == "camera-ray-intervals-v1"
                    and "grid_size" in data
                ):
                    grid_size = data["grid_size"].item()
                    if (
                        type(grid_size) is not int
                        or grid_size < 1
                        or grid_size not in (side, 16, 32, 64)
                        or config.image_size % grid_size
                    ):
                        raise ValueError("invalid photo ray interval grid size")
                    side = grid_size
            if (
                maps.shape != (len(digests), self.manifest["views"], 4, side, side)
                or len(set(digests)) != len(digests)
                or not np.isfinite(maps).all()
            ):
                raise ValueError("invalid canonical surface map targets")
            self.surface_maps = dict(zip(digests, maps, strict=True))
            if any(row["digest"] not in self.surface_maps for row, _ in self.records):
                raise ValueError("surface maps are missing a prepared asset")
        if depth_targets is not None:
            with np.load(depth_targets, allow_pickle=False) as data:
                if data["manifest_sha256"].item() != file_digest(manifest_path):
                    raise ValueError("depth targets do not match the prepared dataset")
                depths = data["depths"]
                digests = data["digests"].tolist()
            side = config.image_size // 4
            if (
                depths.shape != (len(digests), self.manifest["views"], side, side)
                or len(set(digests)) != len(digests)
                or not np.isfinite(depths).all()
                or (depths < 0).any()
            ):
                raise ValueError("invalid view depth targets")
            self.depth_targets = dict(zip(digests, depths))
            if any(row["digest"] not in self.depth_targets for row, _ in self.records):
                raise ValueError("depth targets are missing a prepared asset")
        if geometry_anchors is not None:
            with np.load(geometry_anchors, allow_pickle=False) as data:
                if data["manifest_sha256"].item() != file_digest(manifest_path):
                    raise ValueError(
                        "geometry anchors do not match the prepared dataset"
                    )
                points = data["points"]
                occupied = data["occupied"]
                digests = data["digests"].tolist()
                if use_silhouettes:
                    if "ray_points" not in data or "ray_foreground" not in data:
                        raise ValueError(
                            "the geometry file does not include silhouette rays"
                        )
                    rays = data["ray_points"]
                    foreground = data["ray_foreground"]
            if (
                points.ndim != 2
                or points.shape[1] != 3
                or not len(points)
                or not np.isfinite(points).all()
                or occupied.dtype != np.bool_
                or occupied.shape != (len(digests), len(points))
                or len(set(digests)) != len(digests)
            ):
                raise ValueError("invalid geometry anchor arrays")
            self.anchor_points = torch.from_numpy(points.astype(np.float32))
            self.anchor_labels = {
                digest: torch.from_numpy(labels)
                for digest, labels in zip(digests, occupied)
            }
            if any(row["digest"] not in self.anchor_labels for row, _ in self.records):
                raise ValueError("geometry anchors are missing a prepared asset")
            if use_silhouettes:
                if (
                    rays.ndim != 5
                    or rays.shape[:2] != (len(digests), self.manifest["views"])
                    or rays.shape[-1] != 3
                    or not np.isfinite(rays).all()
                    or foreground.dtype != np.bool_
                    or foreground.shape != rays.shape[:3]
                ):
                    raise ValueError("invalid silhouette ray arrays")
                self.silhouette_rays = {
                    digest: (points_for_views, mask)
                    for digest, points_for_views, mask in zip(digests, rays, foreground)
                }

    def __len__(self):
        return len(self.records) * self.samples_per_asset

    def __getitem__(self, index):
        row, mode = self.records[index // self.samples_per_asset]
        rng = np.random.default_rng([self.seed, self.epoch, index])
        images = torch.zeros(
            self.max_views, 3, self.config.image_size, self.config.image_size
        )
        image_present = torch.zeros(self.max_views, dtype=torch.bool)
        caption = ""
        views = np.empty(0, dtype=np.int64)
        if mode != "image":
            caption = rng.choice(row["captions"]).item()
        with np.load(self.path / row["file"], allow_pickle=False) as arrays:
            if mode != "text":
                view_epoch = self.epoch
                view_rng = rng
                if self.fixed_view_epoch is not None:
                    view_epoch = self.fixed_view_epoch
                    view_rng = np.random.default_rng([self.seed, view_epoch, index])
                if self.view_count_cycle:
                    slot = (view_epoch + index) % len(self.view_count_cycle)
                    count = self.view_count_cycle[slot]
                elif self.single_view_probability is None:
                    count = view_rng.integers(1, self.max_views + 1)
                elif (
                    self.max_views == 1
                    or view_rng.random() < self.single_view_probability
                ):
                    count = 1
                else:
                    count = view_rng.integers(2, self.max_views + 1)
                views = view_rng.choice(
                    self.manifest["views"],
                    size=count,
                    replace=False,
                )
                if self.balance_prefix_elevation:
                    views = balance_first_view(
                        views, arrays["view_cameras"][:, 1], (view_epoch + index) % 3
                    )
                if self.spread_resampled_views and (view_epoch + index) % 4 == 0:
                    views = spread_view_prefixes(
                        views, arrays["view_cameras"][: self.manifest["views"]]
                    )
                if self.cover_resampled_prefixes:
                    views = cover_view_prefixes(
                        views,
                        arrays["view_cameras"][: self.manifest["views"]],
                        self.seed,
                        view_epoch,
                        index,
                        disjoint_groups=self.cover_resampled_groups,
                    )
                images[: len(views)] = torch.stack(
                    [image_tensor(image) for image in arrays["images"][views]]
                )
                image_present[: len(views)] = True
            points = rng.choice(
                self.manifest["points"], size=self.sample_points, replace=False
            )
            surface = rng.choice(
                self.manifest["points"], size=self.sample_points, replace=False
            )
            samples = {
                key: torch.from_numpy(arrays[key][indices])
                for key, indices in (
                    ("points", points),
                    ("sdf", points),
                    ("surface", surface),
                    ("material", surface),
                )
            }
            if self.config.local_image_channels or self.include_view_cameras:
                cameras = torch.zeros(self.max_views, 8)
                if self.include_view_cameras:
                    sizes = torch.zeros(self.max_views, 2, dtype=torch.int32)
                if len(views):
                    if "view_cameras" not in arrays:
                        raise ValueError(
                            "camera-supervised training requires render cameras"
                        )
                    if "view_dimensions" in arrays:
                        dimensions = arrays["view_dimensions"][views]
                    else:
                        dimensions = np.repeat(
                            arrays["view_sizes"][views, None], 2, axis=1
                        )
                    cameras[: len(views)] = camera_targets(
                        torch.as_tensor(
                            arrays["view_cameras"][views], dtype=torch.float32
                        ),
                        torch.as_tensor(dimensions, dtype=torch.float32),
                    )
                    if self.include_view_cameras:
                        sizes[: len(views)] = torch.as_tensor(
                            dimensions, dtype=torch.int32
                        )
                samples["view_cameras"] = cameras
                if self.include_view_cameras:
                    samples["view_dimensions"] = sizes
        if self.anchor_points is not None:
            samples["anchor_points"] = self.anchor_points
            samples["anchor_occupied"] = self.anchor_labels[row["digest"]]
        if self.include_view_indices:
            view_indices = torch.full((self.max_views,), -1, dtype=torch.long)
            view_indices[: len(views)] = torch.from_numpy(views)
            samples["view_indices"] = view_indices
        if self.depth_targets:
            depths = self.depth_targets[row["digest"]]
            target = torch.zeros(self.max_views, *depths.shape[1:])
            target[: len(views)] = torch.from_numpy(depths[views].astype(np.float32))
            samples["view_depths"] = target
        if self.surface_maps:
            maps = self.surface_maps[row["digest"]]
            surface = torch.zeros(self.max_views, *maps.shape[1:])
            surface[: len(views)] = torch.from_numpy(maps[views].astype(np.float32))
            samples["view_surface_maps"] = surface
        if self.surface_brackets:
            points, sdf = self.surface_brackets[row["digest"]]
            chosen = rng.choice(len(points), min(len(points), 512), replace=False)
            samples["bracket_points"] = torch.from_numpy(points[chosen])
            samples["bracket_sdf"] = torch.from_numpy(sdf[chosen])
        if self.photo_albedo:
            colors = self.photo_albedo[row["digest"]]
            target = torch.zeros(self.max_views, *colors.shape[1:])
            target[: len(views)] = torch.from_numpy(colors[views].astype(np.float32))
            samples["photo_albedo"] = target
        if self.silhouette_rays:
            rays, foreground = self.silhouette_rays[row["digest"]]
            capacity = min(self.max_views, 2)
            selected = views[:capacity]
            ray_points = torch.zeros(capacity, *rays.shape[1:])
            target = torch.zeros((capacity, rays.shape[1]), dtype=torch.bool)
            ray_points[: len(selected)] = torch.from_numpy(
                rays[selected].astype(np.float32)
            )
            target[: len(selected)] = torch.from_numpy(foreground[selected])
            samples.update(
                silhouette_points=ray_points,
                silhouette_foreground=target,
                silhouette_present=image_present[:capacity],
            )
        return {
            "images": images,
            "image_present": image_present,
            "tokens": text_tokens(caption, self.config.text_bytes),
            "text_present": torch.tensor(mode != "image"),
            "mode": mode,
            **samples,
        }


def make_demo(root: Path) -> Path:
    import trimesh

    root.mkdir(parents=True, exist_ok=True)
    if any(root.iterdir()):
        raise ValueError("demo output directory must be empty")
    ellipsoid = trimesh.creation.icosphere(subdivisions=2)
    ellipsoid.apply_scale([0.65, 1.0, 0.82])
    named_assets = (
        (
            "box",
            trimesh.creation.box([1.0, 0.55, 0.75]),
            "一个不透明的红色盒子",
            [0.8, 0.03, 0.02, 1],
            0.3,
            0.0,
        ),
        (
            "sphere",
            trimesh.creation.icosphere(subdivisions=2),
            "一个黄色金属球",
            [0.9, 0.65, 0.04, 1],
            0.2,
            0.9,
        ),
        (
            "cylinder",
            trimesh.creation.cylinder(radius=0.48, height=1.2),
            "一个绿色哑光圆柱",
            [0.03, 0.65, 0.05, 1],
            0.7,
            0.0,
        ),
        ("validation", ellipsoid, "一个天蓝色椭球", [0.05, 0.4, 0.9, 1], 0.5, 0.0),
    )
    rows = []
    for name, mesh, caption, color, roughness, metallic in named_assets:
        asset = root / f"{name}.glb"
        mesh.visual = trimesh.visual.texture.TextureVisuals(
            material=trimesh.visual.material.PBRMaterial(
                baseColorFactor=color,
                metallicFactor=metallic,
                roughnessFactor=roughness,
            ),
        )
        atomic_write(asset, trimesh.exchange.gltf.export_glb(mesh))
        rows.append(
            {
                "glb": asset.name,
                "text": caption,
                "split": "val" if name == "validation" else "train",
            }
        )
    atomic_write(
        root / "sources.jsonl",
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode(),
    )
    write_json(
        root / "tiny.json",
        {
            "image_size": 32,
            "patch_size": 8,
            "text_bytes": 64,
            "width": 48,
            "heads": 4,
            "image_layers": 1,
            "text_layers": 1,
            "fusion_layers": 2,
            "plane_tokens": 4,
            "plane_size": 16,
            "plane_channels": 12,
        },
    )
    return root / "sources.jsonl"
