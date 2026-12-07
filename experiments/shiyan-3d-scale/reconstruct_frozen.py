"""Run RGB-to-mesh inference using the frozen Shiyan 3D 1,100-asset preset."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[2]
PRESET = ROOT / "configs" / "shiyan-3d-frozen-1100.json"
ENTRY = Path(__file__).with_name("reconstruct_with_codec.py")


def verify_artifacts(root, definitions):
    files = {}
    for role, artifact in definitions.items():
        path = root / artifact["path"]
        digest = sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        if digest.hexdigest() != artifact["sha256"]:
            raise ValueError(f"{role} checkpoint hash mismatch for {path}")
        files[role] = path
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts-root", required=True, type=Path)
    parser.add_argument("--image", action="append", type=Path, default=[])
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    if args.verify_only:
        if args.image or args.output:
            parser.error("--verify-only takes no images or output")
    elif not 1 <= len(args.image) <= 8 or args.output is None:
        parser.error("provide 1–8 --image paths and --output")
    elif args.output.suffix.lower() not in {".obj", ".glb"}:
        parser.error("output must be .obj or .glb")

    profile = json.loads(PRESET.read_text())
    try:
        files = verify_artifacts(args.artifacts_root, profile["artifacts"])
    except (OSError, ValueError) as error:
        parser.error(str(error))
    if args.verify_only:
        print(f"Verified {profile['name']} ({len(files)} checkpoints)")
        return

    export = profile["export"]
    command = [
        sys.executable,
        str(ENTRY),
        "--geometry-checkpoint",
        str(files["geometry"]),
        "--appearance-checkpoint",
        str(files["appearance"]),
        "--color-calibration",
        str(files["multiview_calibration"]),
        "--single-view-color-calibration",
        str(files["single_view_calibration"]),
        "--resolution",
        str(export["resolution"]),
        "--texture-size",
        str(export["texture_size"]),
        "--atlas-face-group-size",
        str(export["atlas_face_group_size"]),
        "--device",
        args.device,
        "--output",
        str(args.output),
    ]
    for photo in args.image:
        command.extend(("--image", str(photo)))
    raise SystemExit(subprocess.run(command, check=False).returncode)


if __name__ == "__main__":
    main()
