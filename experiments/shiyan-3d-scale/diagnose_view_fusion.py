"""Separate discarded single-view occupancy evidence from geometry none of the views recover."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path
from statistics import mean

import numpy as np
import torch
import trimesh
from PIL import __version__ as pillow_version

import evaluate
from diagnose_view_pairs import prepare
from occupancy_fusion import decode_single_views, occupancy_fusion_from_checkpoint
from shape_codec import (
    codec_from_checkpoint,
    encode_view_prefixes,
    image_encoder_from_checkpoint,
    sample_volume_logits,
)
from shiyan.three_d.assets import CONTAINMENT_METHOD
from shiyan.three_d.data import file_digest, image_tensor, write_json


def fusion_scores(singles, joint, truth):
    union = singles.any(axis=0)
    intersection = singles.all(axis=0)
    # A selector can choose one of the existing predictions at each point.
    singles_oracle = np.where(truth, union, intersection)
    joint_oracle = np.where(truth, union | joint, intersection & joint)
    return {
        "best_single_iou": max(evaluate.occupancy_iou(v, truth) for v in singles),
        "joint_iou": evaluate.occupancy_iou(joint, truth),
        "union_iou": evaluate.occupancy_iou(union, truth),
        "intersection_iou": evaluate.occupancy_iou(intersection, truth),
        "single_support_oracle_iou": evaluate.occupancy_iou(singles_oracle, truth),
        "joint_support_oracle_iou": evaluate.occupancy_iou(joint_oracle, truth),
        "joint_missing_occupied": int((~joint & truth).sum()),
        "joint_missing_occupied_seen_by_single": int((~joint & truth & union).sum()),
        "joint_extra_occupied": int((joint & ~truth).sum()),
        "joint_extra_occupied_rejected_by_single": int(
            (joint & ~truth & ~intersection).sum()
        ),
    }


def cached_input(task):
    points, truth, count, _, _, rendered = evaluate.read_reference(task)
    images, _, _, cameras = rendered
    return images, cameras[:, 0], points[:count], truth[:count]


def cached_tasks(jobs, folder):
    evaluation_path = Path(evaluate.__file__).resolve()
    source_folder = evaluation_path.parents[2] / "shiyan" / "three_d"
    implementation = (
        CONTAINMENT_METHOD,
        np.__version__,
        trimesh.__version__,
        pillow_version,
        file_digest(evaluation_path),
        file_digest(source_folder / "assets.py"),
        file_digest(source_folder / "data.py"),
    )
    for index, row, source, settings in jobs:
        digest = row["digest"]
        job = (source, 28104 + index, [38624, int(digest[:8], 16)], settings, {})
        path = evaluate.reference_cache_path(folder, job, digest, implementation)
        if not path.is_file():
            raise FileNotFoundError(
                f"reference cache missing for {source.stem}: {path}"
            )
        yield path


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "val"), default="val")
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--reference-cache", type=Path)
    args = parser.parse_args()
    if args.workers < 1 or args.output.exists():
        parser.error("use a new output and positive worker count")
    manifest = json.loads((args.dataset / "manifest.json").read_text())
    sources = {
        row["digest"]: Path(row["path"])
        for row in json.loads((args.dataset / "preparation.json").read_text())[
            "sources"
        ]
    }
    settings = (
        manifest["image_size"],
        8,
        manifest.get("render_min_size", manifest["image_size"]),
        manifest.get("vary_camera", False),
        manifest.get("vary_aspect", False),
    )
    jobs = [
        (i, row, sources[row["digest"]], settings)
        for i, row in enumerate(manifest["assets"])
        if row["split"] == args.split
    ]
    if not jobs:
        parser.error("the selected split contains no assets")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.22)
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    codec = codec_from_checkpoint(state).to(device).eval()
    encoder = image_encoder_from_checkpoint(state).to(device).eval()
    codec.load_state_dict(state["codec"])
    encoder.load_state_dict(state["encoder"])
    fusion = occupancy_fusion_from_checkpoint(state)
    if fusion is not None:
        fusion.to(device).eval()
    center, scale = state.get("normalization") or (torch.zeros(1), torch.ones(1))
    center, scale = center.to(device), scale.to(device)
    counts = tuple(range(2, 9))
    order = np.random.default_rng(114).permutation(8)
    rows = []
    worker, tasks = prepare, jobs
    if args.reference_cache is not None:
        worker, tasks = cached_input, list(cached_tasks(jobs, args.reference_cache))
    with ProcessPoolExecutor(
        max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        for (_, _, source, _), (rgb, _, points, truth) in zip(
            jobs, pool.map(worker, tasks), strict=True
        ):
            if not truth.any():
                continue
            images = torch.stack([image_tensor(rgb[i]) for i in order])[None].to(device)
            query = torch.from_numpy(points).to(device)
            present = torch.ones(images.shape[:2], dtype=torch.bool, device=device)
            object_frame = state.get("object_frame", False)
            single_fields = decode_single_views(
                encoder, codec, images, present, center, scale, object_frame
            )
            singles = (
                sample_volume_logits(single_fields[0], query[None].expand(8, -1, -1))
                .cpu()
                .numpy()
                > 0
            )
            scores = {}
            codes = encode_view_prefixes(encoder, images, counts, object_frame)
            for count, code in codes.items():
                field = codec.decode(code * scale + center)
                raw = sample_volume_logits(field, query[None])[0].cpu().numpy() > 0
                if fusion is None:
                    score = fusion_scores(singles[:count], raw, truth)
                else:
                    fused = fusion(field, single_fields[:, :count], present[:, :count])
                    deployed = (
                        sample_volume_logits(fused, query[None])[0].cpu().numpy() > 0
                    )
                    score = fusion_scores(singles[:count], deployed, truth)
                    score["pre_fusion_iou"] = evaluate.occupancy_iou(raw, truth)
                    support = np.concatenate(
                        (singles[:count], raw[None], deployed[None])
                    )
                    available = np.where(
                        truth, support.any(axis=0), support.all(axis=0)
                    )
                    score["combined_support_oracle_iou"] = evaluate.occupancy_iou(
                        available, truth
                    )
                scores[str(count)] = score
            rows.append({"asset": source.stem, "scores": scores})
            if len(rows) % 50 == 0 or len(rows) == len(jobs):
                print(
                    json.dumps({"evaluated": len(rows), "total": len(jobs)}), flush=True
                )
    if not rows:
        parser.error("the selected split has no occupied reference probes")
    summary = {}
    for count in counts:
        values = [row["scores"][str(count)] for row in rows]
        summary[str(count)] = {
            key: mean(v[key] for v in values)
            if key.endswith("iou")
            else sum(v[key] for v in values)
            for key in values[0]
        }
        summary[str(count)]["joint_below_best_single"] = sum(
            v["joint_iou"] < v["best_single_iou"] for v in values
        )
        summary[str(count)]["joint_support_oracle_passing_0_9"] = sum(
            v["joint_support_oracle_iou"] >= 0.9 for v in values
        )
        if fusion is not None:
            summary[str(count)]["combined_support_oracle_passing_0_9"] = sum(
                v["combined_support_oracle_iou"] >= 0.9 for v in values
            )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(
        args.output,
        {
            "checkpoint": str(args.checkpoint),
            "split": args.split,
            "learned_occupancy_fusion": fusion is not None,
            "reference_containment": CONTAINMENT_METHOD,
            "summary": summary,
            "assets": rows,
        },
    )
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
