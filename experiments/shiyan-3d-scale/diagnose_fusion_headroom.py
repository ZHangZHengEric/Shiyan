"""Measure recoverable geometry in the per-photo fields of a current checkpoint."""

import argparse
import json
from pathlib import Path
from statistics import mean

import numpy as np
import torch

import evaluate
from diagnose_view_fusion import fusion_scores
from diagnose_view_spread import cached_assets, geometry_modules
from occupancy_fusion import decode_single_views, occupancy_fusion_from_checkpoint
from shape_codec import encode_view_prefixes, sample_volume_logits
from shiyan.three_d.data import image_tensor, write_json


def measure_asset(rgb, points, truth, modules, device, fusion=None):
    encoder, codec, center, scale, frame = modules
    order = np.random.default_rng(114).permutation(len(rgb))
    images = torch.stack([image_tensor(rgb[i]) for i in order])[None].to(device)
    present = torch.ones(images.shape[:2], dtype=torch.bool, device=device)
    probes = torch.from_numpy(points).to(device)
    counts = tuple(range(2, 9))
    singles = decode_single_views(encoder, codec, images, present, center, scale, frame)
    per_photo = (
        sample_volume_logits(singles[0], probes[None].expand(8, -1, -1)).cpu().numpy()
        > 0
    )
    fields = encode_view_prefixes(encoder, images, counts, frame)
    scores = {}
    for count, code in fields.items():
        volume = codec.decode(code * scale + center)
        original_logits = sample_volume_logits(volume, probes[None])[0]
        joint = original_logits.cpu().numpy() > 0
        scores[str(count)] = fusion_scores(per_photo[:count], joint, truth)
        if fusion is not None:
            corrected = fusion(volume, singles[:, :count], present[:, :count])
            corrected_logits = sample_volume_logits(corrected, probes[None])[0]
            labels = torch.as_tensor(truth, device=device)
            original_correct = (original_logits > 0) == labels
            changes = {}
            for gain in (0.125, 0.25, 0.5, 1.0):
                prediction = torch.lerp(original_logits, corrected_logits, gain) > 0
                correct = prediction == labels
                changes[str(gain)] = {
                    "iou": float(
                        (prediction & labels).sum() / (prediction | labels).sum()
                    ),
                    "fixed": int((correct & ~original_correct).sum()),
                    "regressions": int((~correct & original_correct).sum()),
                }
            scores[str(count)]["candidate_changes"] = changes
    return scores


def summarize(rows):
    results = {}
    for count in map(str, range(2, 9)):
        data = [row["scores"][count] for row in rows]
        possible = [row["joint_support_oracle_iou"] for row in data]
        joint = [row["joint_iou"] for row in data]
        results[count] = {
            "mean_joint_iou": mean(joint),
            "mean_if_oracle_selects_state": mean(possible),
            "actual_passing_090": sum(score >= 0.90 for score in joint),
            "oracle_passing_090": sum(score >= 0.90 for score in possible),
            "recallable_missing": sum(
                row["joint_missing_occupied_seen_by_single"] for row in data
            ),
            "joint_missing": sum(row["joint_missing_occupied"] for row in data),
            "repairable_extra": sum(
                row["joint_extra_occupied_rejected_by_single"] for row in data
            ),
            "joint_extra": sum(row["joint_extra_occupied"] for row in data),
        }
        gains = data[0].get("candidate_changes")
        if gains is not None:
            results[count]["candidate_changes"] = {
                gain: {
                    "mean_iou": mean(
                        row["candidate_changes"][gain]["iou"] for row in data
                    ),
                    "fixed": sum(
                        row["candidate_changes"][gain]["fixed"] for row in data
                    ),
                    "regressions": sum(
                        row["candidate_changes"][gain]["regressions"] for row in data
                    ),
                }
                for gain in gains
            }
    return results


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--reference-cache", type=Path, required=True)
    parser.add_argument("--reference-report", type=Path, required=True)
    parser.add_argument("--candidate-checkpoint", type=Path)
    parser.add_argument("--split", choices=("train", "val"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("use a new output filename")
    formal = json.loads(args.reference_report.read_text())
    if (
        formal["view_source"] != "held-out"
        or formal["reference_cameras"]
        or Path(formal["geometry_checkpoint_path"]).resolve()
        != args.checkpoint.resolve()
    ):
        parser.error("the held-out field report and checkpoint must match")
    previous = {
        row["asset"]: {r["views"]: r for r in row["results"]}
        for row in formal["assets"]
        if row["split"] == args.split
    }
    assets = list(cached_assets(args.dataset, args.split, args.reference_cache))
    if not assets or {name for name, _ in assets} != previous.keys():
        parser.error("the held-out report must cover the entire selected split")
    for _, cache in assets:
        if not cache.is_file():
            raise FileNotFoundError(f"missing held-out reference cache {cache}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.20)
    modules = geometry_modules(args.checkpoint, device)
    fusion = None
    if args.candidate_checkpoint is not None:
        original = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        candidate = torch.load(
            args.candidate_checkpoint, map_location="cpu", weights_only=True
        )
        for component in ("encoder", "codec"):
            if candidate[component].keys() != original[component].keys() or not all(
                torch.equal(tensor, candidate[component][key])
                for key, tensor in original[component].items()
            ):
                parser.error(
                    "the candidate must retain the original RGB geometry weights"
                )
        fusion = occupancy_fusion_from_checkpoint(candidate)
        if fusion is None:
            parser.error("the candidate checkpoint must contain a fusion layer")
        fusion.to(device).eval()
    rows = []
    deltas = []
    for name, cache in assets:
        points, truth, count, _, _, (rgb, _, _, _) = evaluate.read_reference(cache)
        if len(rgb) != 8 or not truth[:count].any():
            raise ValueError(f"incomplete cached reference for {name}")
        if any(
            x["uniform_occupancy"]["reference"] != int(truth[:count].sum())
            for x in previous[name].values()
        ):
            raise ValueError(f"held-out reference labels disagree for {name}")
        scores = measure_asset(
            rgb, points[:count], truth[:count], modules, device, fusion
        )
        deltas.extend(
            abs(result["joint_iou"] - previous[name][int(views)]["uniform_iou"])
            for views, result in scores.items()
        )
        rows.append({"asset": name, "scores": scores})
        if len(rows) % 10 == 0 or len(rows) == len(assets):
            print(
                json.dumps({"evaluated": len(rows), "expected": len(assets)}),
                flush=True,
            )
    report = summarize(rows)
    write_json(
        args.output,
        {
            "assets": len(rows),
            "split": args.split,
            "geometry_checkpoint": str(args.checkpoint),
            "candidate_checkpoint": str(args.candidate_checkpoint)
            if fusion is not None
            else None,
            "tested_field": "decoded occupancy before tetrahedral refinement",
            "reference_assisted_selector": True,
            "max_delta_from_archived_joint": max(deltas),
            "exactly_reproduced_joint": sum(delta == 0 for delta in deltas),
            "summary": report,
            "rows": rows,
        },
    )
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
