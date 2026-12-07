"""Test how much geometry a frozen decoder can express with optimized latent codes."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path
from statistics import mean

import numpy as np
import torch
from torch.nn import functional as F

from diagnose_geometry_codec import image_projection, load_grid, probes
from evaluate import occupancy_iou
from shape_codec import (
    codec_from_checkpoint,
    encode_view_prefixes,
    fixed_training_view_indices,
    fixed_training_view_pool,
    image_encoder_from_checkpoint,
    occupancy_mass_loss,
    sample_volume_logits,
    surface_volume_loss,
    uniform_probe_loss,
    volume_loss,
)
from shiyan.three_d.assets import CONTAINMENT_METHOD
from shiyan.three_d.data import file_digest, image_tensor, write_json
from uniform_geometry_probes import UniformGeometryProbes


def select_assets(assets, labels, count, split):
    selected = []
    for group in ("train", "val") if split == "all" else (split,):
        ranked = sorted(
            ((index, row) for index, row in enumerate(assets) if row["split"] == group),
            key=lambda entry: int(labels[entry[1]["digest"]].sum()),
        )
        size = min(count, len(ranked))
        selected.extend(
            ranked[(2 * index + 1) * len(ranked) // (2 * size)] for index in range(size)
        )
    return selected


def training_probes(dataset, rows, device):
    points, signed = [], []
    for _, row in rows:
        with np.load(dataset / row["file"], allow_pickle=False) as cache:
            distance = cache["sdf"]
            candidates = np.flatnonzero(np.abs(distance) <= 0.08)
            rng = np.random.default_rng([174, int(row["digest"][:8], 16)])
            chosen = rng.choice(candidates, 1024, replace=len(candidates) < 1024)
            points.append(cache["points"][chosen])
            signed.append(distance[chosen])
    return tuple(
        torch.from_numpy(np.stack(values)).to(device) for values in (points, signed)
    )


def fit_batch(
    codec, target, points, signed, steps, probes=None, indices=None, projection=None
):
    with torch.no_grad():
        reference = codec.encode(target)
        if projection is None:
            initial = reference
        else:
            basis, offset, center, scale = projection
            initial = (((reference - center) / scale).flatten(1) - offset) @ basis

    def reconstruct(parameter):
        if projection is None:
            return parameter
        latent = (parameter @ basis.T + offset).reshape_as(reference)
        return latent * scale + center

    start = reconstruct(initial)
    parameter = initial.clone().requires_grad_(True)
    optimizer = torch.optim.Adam([parameter], lr=0.045)
    for _ in range(steps):
        code = reconstruct(parameter)
        predicted = codec.decode(code)
        loss = (
            volume_loss(predicted, target)
            + 0.5 * surface_volume_loss(predicted, points, signed)
            + 0.1 * occupancy_mass_loss(predicted, target)
            + 0.002 * F.mse_loss(code, start)
        )
        if probes is not None:
            exact_points, occupied = probes.draw(indices)
            exact_logits = sample_volume_logits(predicted, exact_points)
            loss = loss + 0.65 * uniform_probe_loss(exact_logits, occupied)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    return start, reconstruct(parameter.detach())


def refine_on_probes(codec, start, steps, probes, indices, learning_rate):
    def selection_iou(code):
        predicted = sample_volume_logits(codec.decode(code), selection_xyz) > 0
        overlap = (predicted & selection_labels).sum(dim=-1)
        union = (predicted | selection_labels).sum(dim=-1)
        return overlap / union.clamp_min(1)

    selection_xyz, selection_labels = probes.selection(indices)
    with torch.no_grad():
        best = start.clone()
        best_score = selection_iou(start)
        initial_score = best_score.clone()
    code = start.clone().requires_grad_(True)
    optimizer = torch.optim.Adam([code], lr=learning_rate)
    for step in range(1, steps + 1):
        points, occupied = probes.draw(indices)
        logits = sample_volume_logits(codec.decode(code), points)
        loss = uniform_probe_loss(logits, occupied) + 0.02 * F.mse_loss(code, start)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step % 10 == 0 or step == steps:
            with torch.no_grad():
                score = selection_iou(code)
                improved = score > best_score
                best[improved] = code[improved]
                best_score = torch.maximum(best_score, score)
    return start, best, initial_score.cpu().tolist(), best_score.cpu().tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--grid", type=Path, required=True)
    parser.add_argument(
        "--ranking-grid",
        type=Path,
        help="Use a common reference grid to select the same assets across resolutions",
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "val", "all"), default="all")
    parser.add_argument("--uniform-probes", type=Path)
    parser.add_argument(
        "--probe-refinement",
        action="store_true",
        help="Fit and select updates on disjoint sets of training probes",
    )
    parser.add_argument("--latent-targets", type=Path)
    parser.add_argument("--asset", action="append", default=[])
    parser.add_argument("--assets-per-split", type=int, default=20)
    parser.add_argument("--steps", type=int, default=180)
    parser.add_argument("--image-subspace", action="store_true")
    parser.add_argument("--from-fixed-images", action="store_true")
    parser.add_argument("--probe-learning-rate", type=float, default=0.004)
    args = parser.parse_args()
    if min(args.assets_per_split, args.steps) < 1:
        parser.error("asset and optimization step counts must be positive")
    if args.probe_refinement and not args.uniform_probes:
        parser.error("--probe-refinement requires --uniform-probes")
    if not np.isfinite(args.probe_learning_rate) or args.probe_learning_rate <= 0:
        parser.error("--probe-learning-rate must be finite and positive")
    if args.from_fixed_images and not args.probe_refinement:
        parser.error("--from-fixed-images requires --probe-refinement")
    if args.image_subspace and args.probe_refinement:
        parser.error("--image-subspace uses full grid fitting")
    if (args.uniform_probes or args.latent_targets) and args.split != "train":
        parser.error(
            "training probe and latent archives are available only for --split train"
        )
    if args.asset and args.latent_targets:
        parser.error("a training latent archive must cover the complete split")
    if args.output.exists() or (args.latent_targets and args.latent_targets.exists()):
        parser.error("use new report and latent archive paths")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.20)
    manifest_path = args.dataset / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    sources = {
        row["digest"]: Path(row["path"])
        for row in json.loads((args.dataset / "preparation.json").read_text())[
            "sources"
        ]
    }
    side, labels = load_grid(args.grid)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if checkpoint["grid_size"] != side:
        parser.error("the label grid must match the shape checkpoint")
    codec = codec_from_checkpoint(checkpoint).to(device).eval().requires_grad_(False)
    codec.load_state_dict(checkpoint["codec"])
    encoder = None
    if args.from_fixed_images:
        if checkpoint.get("fixed_training_examples") != file_digest(manifest_path):
            parser.error("use a fixed-image checkpoint for the same manifest")
        encoder = image_encoder_from_checkpoint(checkpoint).to(device).eval()
        encoder.load_state_dict(checkpoint["encoder"])
        center, scale = checkpoint.get("normalization") or (
            torch.zeros(1),
            torch.ones(1),
        )
        center, scale = center.to(device), scale.to(device)
        view_pool = fixed_training_view_pool(manifest)
    with torch.no_grad():
        projection = (
            image_projection(checkpoint, device) if args.image_subspace else None
        )
    train_rows = [row for row in manifest["assets"] if row["split"] == "train"]
    train_index = {row["digest"]: i for i, row in enumerate(train_rows)}
    if args.latent_targets and args.assets_per_split < len(train_rows):
        parser.error("a training latent archive must cover all training assets")
    if args.asset:
        requested = set(args.asset)
        selected = [
            (index, row)
            for index, row in enumerate(manifest["assets"])
            if (args.split == "all" or row["split"] == args.split)
            and sources[row["digest"]].stem in requested
        ]
        if (
            len(selected) != len(requested)
            or {sources[row["digest"]].stem for _, row in selected} != requested
        ):
            parser.error("requested asset names must match the chosen split one to one")
    else:
        ranking_labels = (
            labels if args.ranking_grid is None else load_grid(args.ranking_grid)[1]
        )
        selected = select_assets(
            manifest["assets"], ranking_labels, args.assets_per_split, args.split
        )
        del ranking_labels
    if not selected:
        parser.error("the selected split contains no assets")
    training_exact = None
    if args.uniform_probes:
        training_exact = UniformGeometryProbes(
            args.uniform_probes,
            manifest_path,
            [(row, "image") for row in train_rows],
            8192,
            device,
            reserve=16384 if args.probe_refinement else 0,
        )
    jobs = [(index, sources[row["digest"]]) for index, row in selected]
    with ProcessPoolExecutor(
        max_workers=6, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        heldout = list(pool.map(probes, jobs))
    results = []
    codes = []
    for start in range(0, len(selected), 4):
        batch = selected[start : start + 4]
        references = heldout[start : start + len(batch)]
        target = (
            torch.cat([labels[row["digest"]] for _, row in batch]).float().to(device)
        )
        indices = (
            None
            if training_exact is None
            else torch.tensor(
                [train_index[row["digest"]] for _, row in batch], device=device
            )
        )
        selection_scores = None
        if args.probe_refinement:
            with torch.no_grad():
                if encoder is None:
                    initial = codec.encode(target)
                else:
                    photo_batches = []
                    for _, row in batch:
                        views = fixed_training_view_indices(
                            train_index[row["digest"]], view_pool
                        )
                        with np.load(
                            args.dataset / row["file"], allow_pickle=False
                        ) as cache:
                            photo_batches.append(
                                torch.stack(
                                    [
                                        image_tensor(image)
                                        for image in cache["images"][views]
                                    ]
                                )
                            )
                    images = torch.stack(photo_batches).to(device)
                    initial = (
                        encode_view_prefixes(
                            encoder,
                            images,
                            tuple(range(1, 9)),
                            checkpoint.get("object_frame", False),
                        )[8]
                        * scale
                        + center
                    )
            original, fitted, initial_selection, fitted_selection = refine_on_probes(
                codec,
                initial,
                args.steps,
                training_exact,
                indices,
                args.probe_learning_rate,
            )
            selection_scores = list(
                zip(initial_selection, fitted_selection, strict=True)
            )
        else:
            points, signed = training_probes(args.dataset, batch, device)
            original, fitted = fit_batch(
                codec,
                target,
                points,
                signed,
                args.steps,
                training_exact,
                indices,
                projection,
            )
        if args.latent_targets:
            codes.append(fitted.cpu().numpy())
        independent = torch.from_numpy(np.stack([pair[0] for pair in references])).to(
            device
        )
        with torch.no_grad():
            before = (
                sample_volume_logits(codec.decode(original), independent).cpu().numpy()
                > 0
            )
            after = (
                sample_volume_logits(codec.decode(fitted), independent).cpu().numpy()
                > 0
            )
        for index, ((_, row), (_, truth), old, new) in enumerate(
            zip(batch, references, before, after, strict=True)
        ):
            result = {
                "asset": sources[row["digest"]].stem,
                "digest": row["digest"],
                "split": row["split"],
                "initial_iou": occupancy_iou(old, truth),
                "fitted_iou": occupancy_iou(new, truth),
            }
            if selection_scores is not None:
                result["initial_selection_iou"], result["fitted_selection_iou"] = (
                    selection_scores[index]
                )
            results.append(result)
        print(json.dumps({"fitted": len(results), "total": len(selected)}), flush=True)
    summary = {}
    for split in ("train", "val"):
        rows = [row for row in results if row["split"] == split]
        summary[split] = {
            mode: {
                "mean": mean(scores),
                "meeting_0_9": sum(score >= 0.9 for score in scores),
                "scored": len(scores),
            }
            for mode in ("initial_iou", "fitted_iou")
            if (scores := [row[mode] for row in rows if row[mode] is not None])
        }
    if args.latent_targets:
        args.latent_targets.parent.mkdir(parents=True, exist_ok=True)
        with args.latent_targets.open("xb") as stream:
            np.savez_compressed(
                stream,
                manifest_sha256=file_digest(manifest_path),
                geometry_sha256=file_digest(args.checkpoint),
                digests=np.array([row["digest"] for _, row in selected]),
                codes=np.concatenate(codes),
            )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(
        args.output,
        {
            "checkpoint": str(args.checkpoint),
            "grid": str(args.grid),
            "ranking_grid": str(args.ranking_grid or args.grid),
            "steps": args.steps,
            "initialization": "fixed-eight-images"
            if args.from_fixed_images
            else "reference-grid",
            "selection_probes": 16384 if args.probe_refinement else 0,
            "probe_learning_rate": args.probe_learning_rate
            if args.probe_refinement
            else None,
            "image_subspace_rank": projection[0].shape[1]
            if projection is not None
            else None,
            "reference_containment": CONTAINMENT_METHOD,
            "summary": summary,
            "assets": results,
        },
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
