"""Collect aligned training surfaces and fit a per-point projected-color selector."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import trimesh
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from evaluate import reference_material_surface
from photo_color_choice import PhotoColorChoice, choose_colors, sample_color_choices
from reconstruct_with_codec import CodecReconstruction
from shiyan.three_d.assets import Asset, linear_to_srgb
from shiyan.three_d.data import file_digest, image_tensor, write_json
from shiyan.three_d.export import extract_mesh
from shiyan.three_d.model import text_tokens


VIEW_COUNTS = (1, 8)


@torch.inference_mode()
def collect(args):
    torch.cuda.set_per_process_memory_fraction(0.14)
    data = args.dataset
    manifest_path = data / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    rows = [row for row in manifest["assets"] if row["split"] == "train"]
    sources = {
        row["digest"]: Path(row["path"])
        for row in json.loads((data / "preparation.json").read_text())["sources"]
    }
    # An asset-disjoint calibration fold remains entirely inside train.
    rows = sorted(rows, key=lambda row: row["digest"])
    if len(rows) < 500 or len({row["digest"] for row in rows}) != len(rows):
        raise ValueError("Expected the prepared complex-asset training split")
    if args.limit is not None:
        rows = rows[: args.limit]
    args.samples.mkdir(parents=True, exist_ok=True)
    signature = {"manifest": file_digest(manifest_path), "resolution": args.resolution}
    signature.update(
        {
            name: file_digest(getattr(args, name))
            for name in ("geometry", "appearance", "calibration", "albedo")
        }
    )
    metadata = args.samples / "metadata.json"
    if metadata.exists():
        if json.loads(metadata.read_text()) != signature:
            raise ValueError(
                "Existing samples were collected with different assets or checkpoints"
            )
    else:
        write_json(metadata, signature)
    device = torch.device("cuda")
    model = (
        CodecReconstruction(
            args.geometry,
            args.appearance,
            args.calibration,
            native_albedo_checkpoint=args.albedo,
        )
        .to(device)
        .eval()
    )
    tokens = text_tokens("", model.config.text_bytes)[None].to(device)
    absent = torch.zeros(1, dtype=torch.bool, device=device)
    for index, row in enumerate(rows, 1):
        digest = row["digest"]
        destination = args.samples / f"{digest}.npz"
        if destination.is_file():
            continue
        rng = np.random.default_rng([9302, int(digest[:8], 16)])
        with np.load(data / row["file"], allow_pickle=False) as packed:
            order = rng.choice(len(packed["images"]), 8, replace=False)
            images = torch.stack([image_tensor(packed["images"][i]) for i in order])[
                None
            ].to(device)
        reference = Asset(sources[digest])
        points, material = reference_material_surface(reference, 11202 + index)
        points, truth = points[::8], linear_to_srgb(material[::8, :3])
        observed_rows, supported_rows, feature_rows, base_rows, truth_rows, views = (
            [] for _ in range(6)
        )
        for count in VIEW_COUNTS:
            present = torch.ones((1, count), dtype=torch.bool, device=device)
            field = model.encode(images[:, :count], present, tokens, absent)
            if not field.projected_views:
                continue
            try:
                vertices, faces = extract_mesh(model, field, args.resolution, 32768)
            except ValueError as error:
                if str(error) != "the mesh head did not predict a valid surface":
                    raise
                continue
            mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
            closest, distances, _ = trimesh.proximity.closest_point(mesh, points)
            matched = distances <= 0.025
            if not matched.any():
                continue
            query = torch.as_tensor(
                closest[matched], dtype=torch.float32, device=device
            )[None]
            prior = model.material_prior(field, query)
            fallback = model.material(field, query)
            observed, support, features, base = sample_color_choices(
                prior, fallback, query, field
            )
            usable = support[..., 0].amax(dim=0) > 0
            if not usable.any():
                continue
            unused = 8 - len(observed)
            observed_rows.append(
                F.pad(observed[:, usable], (0, 0, 0, 0, 0, unused))
                .transpose(0, 1)
                .cpu()
                .numpy()
            )
            supported_rows.append(
                F.pad(support[:, usable], (0, 0, 0, 0, 0, unused))
                .transpose(0, 1)
                .cpu()
                .numpy()
            )
            feature_rows.append(
                F.pad(features[:, usable], (0, 0, 0, 0, 0, unused))
                .transpose(0, 1)
                .cpu()
                .numpy()
            )
            base_rows.append(base[usable].cpu().numpy())
            truth_rows.append(truth[matched][usable.cpu().numpy()])
            views.append(np.full(int(usable.sum()), count, dtype=np.int8))
        temporary = destination.with_suffix(".tmp")
        with temporary.open("wb") as stream:
            if not views:
                np.savez_compressed(stream, views=np.empty(0, dtype=np.int8))
            else:
                np.savez_compressed(
                    stream,
                    views=np.concatenate(views),
                    **{
                        key: np.concatenate(items).astype(np.float16)
                        for key, items in zip(
                            ("observed", "support", "features", "base", "truth"),
                            (
                                observed_rows,
                                supported_rows,
                                feature_rows,
                                base_rows,
                                truth_rows,
                            ),
                            strict=True,
                        )
                    },
                )
        temporary.replace(destination)
        if index % 5 == 0 or index == len(rows):
            print(json.dumps({"collected": index, "expected": len(rows)}), flush=True)


def load_samples(paths):
    keys = ("observed", "support", "features", "base", "truth", "views")
    columns = [[] for _ in keys]
    included = 0
    for path in paths:
        with np.load(path, allow_pickle=False) as record:
            if not len(record["views"]):
                continue
            included += 1
            for key, items in zip(keys, columns, strict=True):
                items.append(record[key])
    if not included:
        raise ValueError("No valid projected training points")
    return included, [
        torch.from_numpy(np.concatenate(items)).float() for items in columns
    ]


def fit(args):
    paths = sorted(args.samples.glob("*.npz"))
    train_paths = [path for path in paths if int(path.stem[:8], 16) % 5 != 0]
    valid_paths = [path for path in paths if int(path.stem[:8], 16) % 5 == 0]
    train_count, (observed, support, features, base, truth, _) = load_samples(
        train_paths
    )
    valid_count, validation = load_samples(valid_paths)
    eligible = support[..., 0] > 0
    errors = (observed - truth[:, None]).abs().mean(-1) - (base - truth).abs().mean(-1)[
        :, None
    ]
    dataset = TensorDataset(features[eligible], errors[eligible])
    torch.manual_seed(7752)
    model = PhotoColorChoice()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    loader = DataLoader(dataset, batch_size=1024, shuffle=True)
    for _ in range(args.epochs):
        for x, y in loader:
            loss = F.smooth_l1_loss(model(x), y, beta=0.05)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
    observed, support, features, base, truth, views = validation
    scores = []
    with torch.inference_mode():
        for strength in (0.0, 0.25, 0.5, 0.75, 1.0):
            for margin in (0.0, 0.01, 0.02, 0.04):
                color, changed = choose_colors(
                    model,
                    observed.transpose(0, 1),
                    support.transpose(0, 1),
                    features.transpose(0, 1),
                    base,
                    margin,
                    strength,
                )
                error = 255 * (color - truth).abs().mean(-1)
                scores.append(
                    {
                        "strength": strength,
                        "margin": margin,
                        "mae": float(error.mean()),
                        "changed_fraction": float(changed.float().mean()),
                        "mae_by_views": {
                            str(count): float(error[views == count].mean())
                            for count in VIEW_COUNTS
                            if (views == count).any()
                        },
                    }
                )
    best = min(scores, key=lambda result: result["mae"])
    args.output.mkdir(parents=True, exist_ok=False)
    checkpoint = {
        "format": "photo-color-choice-v1",
        "model": model.state_dict(),
        "margin": best["margin"],
        "strength": best["strength"],
        "training_signature": json.loads((args.samples / "metadata.json").read_text()),
    }
    torch.save(checkpoint, args.output / "selector.pt")
    write_json(
        args.output / "verified-train-calibration.json",
        {
            "processed_assets": len(paths),
            "supervised_assets": train_count,
            "calibration_assets": valid_count,
            "supervised_observations": len(dataset),
            "calibration_points": len(base),
            "baseline": scores[0],
            "selected": best,
            "ranker_input_uses_asset_ids": False,
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    generator = modes.add_parser("collect")
    for name in (
        "dataset",
        "geometry",
        "appearance",
        "calibration",
        "albedo",
        "samples",
    ):
        generator.add_argument(f"--{name}", required=True, type=Path)
    generator.add_argument("--resolution", type=int, default=128)
    generator.add_argument("--limit", type=int)
    trainer = modes.add_parser("fit")
    trainer.add_argument("--samples", required=True, type=Path)
    trainer.add_argument("--output", required=True, type=Path)
    trainer.add_argument("--epochs", type=int, default=10)
    args = parser.parse_args()
    if args.mode == "collect":
        collect(args)
    else:
        fit(args)


if __name__ == "__main__":
    main()
