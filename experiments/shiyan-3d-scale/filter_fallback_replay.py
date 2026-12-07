"""Keep training probes whose wrong sign is corrected by a fallback mesh."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from mesh_error_replay import MeshErrorReplay
from native_codec import decode_geometry
from shape_codec import (
    codec_from_checkpoint,
    encode_view_prefixes,
    fixed_training_view_indices,
    fixed_training_view_pool,
    image_encoder_from_checkpoint,
    retained_training_margins,
    retention_conditioning,
    same_checkpoint_value,
    sample_mesh_lattice,
)
from shiyan.three_d.data import file_digest, image_tensor
from shiyan.three_d.mesh_head import mesh_head_from_checkpoint


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "dataset",
        "checkpoint",
        "audit",
        "fallback-checkpoint",
        "fallback-audit",
        "replay",
        "output",
    ):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("use a new output path")
    manifest_path = args.dataset / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    records = [(r, None) for r in manifest["assets"] if r["split"] == "train"]
    training = SimpleNamespace(path=args.dataset, manifest=manifest, records=records)
    checkpoints = (args.checkpoint, args.fallback_checkpoint)
    audits = (args.audit, args.fallback_audit)
    states = [torch.load(p, map_location="cpu", weights_only=True) for p in checkpoints]
    if not same_checkpoint_value(*(retention_conditioning(state) for state in states)):
        parser.error(
            "teachers must share fixed training conditioning and mesh extraction"
        )
    for path, state in zip(audits, states, strict=True):
        audit = json.loads(path.read_text())
        if (
            state.get("fixed_training_examples") != file_digest(manifest_path)
            or not audit.get("mesh_coarse_displacement")
            or audit["resolution"] != state.get("mesh_training_resolution")
        ):
            parser.error("teacher and audit must use the same fixed-photo mesh lattice")
    primary, fallback = [
        retained_training_margins(audit, checkpoint, training, paired_probes=True)
        for audit, checkpoint in zip(audits, checkpoints, strict=True)
    ]
    selected = [
        i
        for i, (a, b) in enumerate(zip(primary, fallback, strict=True))
        if a is None and b is not None
    ]
    if not selected:
        parser.error("the fallback teacher adds no verified training asset")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.22)
    replay = MeshErrorReplay(
        args.replay, manifest_path, args.checkpoint, records, device
    )
    with np.load(args.replay, allow_pickle=False) as archive:
        payload = dict(archive)
    positions = {key: i for i, key in enumerate(payload["digests"].tolist())}
    encoder = image_encoder_from_checkpoint(states[0]).to(device).eval()
    encoder.load_state_dict(states[0]["encoder"])
    codecs, heads = [], []
    for state in states:
        codec = codec_from_checkpoint(state).to(device).eval()
        codec.load_state_dict(state["codec"])
        codecs.append(codec)
        heads.append(
            mesh_head_from_checkpoint(state, coarse_displacement=True).to(device).eval()
        )
    center, scale = (tensor.to(device) for tensor in states[0]["normalization"])
    counts = range(1, 9)
    pool = fixed_training_view_pool(manifest)
    for index in selected:
        row, _ = records[index]
        position = positions[row["digest"]]
        fixed = fixed_training_view_indices(index, pool)
        with np.load(args.dataset / row["file"], allow_pickle=False) as cache:
            photos = torch.stack(
                [image_tensor(photo) for photo in cache["images"][fixed]]
            )
        codes = encode_view_prefixes(
            encoder, photos[None].to(device), counts, states[0]["object_frame"]
        )
        for views, code in codes.items():
            points = replay.points[index, views - 1]
            valid = replay.valid[index, views - 1]
            occupied = torch.arange(2, device=device)[:, None] == 0
            matches = []
            for codec, head, state in zip(codecs, heads, states, strict=True):
                volume, detail = decode_geometry(codec, code * scale + center)
                bounds = (
                    head.mesh_bounds(volume) if state["mesh_compact_bounds"] else None
                )
                lattice = head.refined_lattice(
                    volume,
                    state["mesh_training_resolution"],
                    bounds=bounds,
                    detail=detail,
                )
                if bounds is not None:
                    lattice = (*lattice, bounds)
                signs = (
                    sample_mesh_lattice(lattice, points.flatten(0, 1)[None]).reshape_as(
                        valid
                    )
                    > 0
                )
                matches.append(signs == occupied)
                del lattice, volume, detail
            corrected = valid & ~matches[0] & matches[1]
            for side in range(2):
                filtered = points[side, corrected[side]].cpu().numpy()
                target = payload["points"][position, views - 1, side]
                target.fill(0)
                target[: len(filtered)] = filtered
                payload["sizes"][position, views - 1, side] = len(filtered)
        if not payload["sizes"][position].any():
            parser.error(f"the fallback fixes no archived probe for {row['digest']}")
        print(
            json.dumps(
                {
                    "digest": row["digest"],
                    "corrected": payload["sizes"][position].tolist(),
                }
            ),
            flush=True,
        )
    payload["corrected_by_checkpoint_sha256"] = file_digest(args.fallback_checkpoint)
    with args.output.open("xb") as output:
        np.savez_compressed(output, **payload)


if __name__ == "__main__":
    main()
