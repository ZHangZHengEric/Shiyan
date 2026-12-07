"""Render already accepted assets while the remaining sources download."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import monotonic, sleep

import numpy as np

from shiyan.three_d.data import file_digest, prepare_asset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=24)
    args = parser.parse_args()
    (args.output / "assets").mkdir(parents=True, exist_ok=True)
    processed = set()
    errors = []
    start = monotonic()
    idle = start
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        while monotonic() - idle < 900:
            if not args.state.exists():
                sleep(3)
                continue
            with np.load(args.state, allow_pickle=False) as state:
                accepted = json.loads(state["accepted"].item())
                total = int(state["target"])
            pending = [row for row in accepted if row["id"] not in processed]
            tasks = [
                (
                    {"path": row["glb"], "digest": file_digest(Path(row["glb"]))},
                    args.output,
                    256,
                    12,
                    8192,
                    42,
                    128,
                    True,
                    True,
                )
                for row in pending
            ]
            for row, (_, error) in zip(pending, pool.map(prepare_asset, tasks)):
                if error:
                    errors.append({"id": row["id"], "reason": error})
                processed.add(row["id"])
            if pending:
                idle = monotonic()
                print(
                    json.dumps(
                        {
                            "cached": len(processed) - len(errors),
                            "failed": len(errors),
                            "accepted": len(accepted),
                            "target": total,
                        }
                    ),
                    flush=True,
                )
            if len(processed) >= total:
                break
            sleep(3)
    if errors:
        (args.output / "precompute-errors.json").write_text(
            json.dumps(errors, indent=2) + "\n"
        )


if __name__ == "__main__":
    main()
