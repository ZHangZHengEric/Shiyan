"""Compare perceptual weights on the same RGB crops and check for grid-phase artifacts."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from lpips import LPIPS

from aligned_motion_edges import evaluate
from score_native_detail import sequence_errors
from profile_train_edges import luminance, measure, select_edges


def phases(original, output, origin):
    error = output.astype("f") - original.astype("f")
    moving = np.abs(np.diff(original.astype("f").mean(-1), axis=0)) >= 5
    within = np.arange(1, len(original)) % 4 != 0
    result = np.zeros((2, 16, 2))
    for axis, offset in [(1, origin[1]), (2, origin[0])]:
        diff = np.abs(np.diff(error[1:][within], axis=axis)).mean(-1)
        indexes = np.arange(1, moving.shape[axis])
        mask = np.take(moving[within], indexes, axis=axis)
        for phase in range(16):
            pick = (indexes + offset) % 16 == phase
            values = np.compress(pick, diff, axis=axis)[
                np.compress(pick, mask, axis=axis)
            ]
            result[axis - 1, phase] = (values.sum(dtype="d"), values.size)
    return result


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("old", "new", "specs", "out"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    specs = json.loads(args.specs.read_text())
    torch.hub.set_dir(str(args.old / "perceptual-cache"))
    perceptual = LPIPS(net="squeeze", version="0.1", verbose=False).cuda().eval()
    cases = {
        "0": args.old / "compare/transport_l1-3072",
        "0.05": args.old / "compare/transport_lpips-3072",
    }
    cases.update(
        {str(w): args.new / "compare" / f"w{w}-3072" for w in (0.025, 0.1, 0.2)}
    )

    def tensor(x):
        return torch.from_numpy(x).cuda().permute(0, 3, 1, 2).float() / 255

    with (
        (args.out / "weights.tsv").open("w") as scores,
        (args.out / "phases.tsv").open("w") as grid,
    ):
        rows = csv.writer(scores, delimiter="\t", lineterminator="\n")
        rows.writerow(
            [
                "weight",
                "hand_psnr_u8",
                "edge_width_px",
                "aligned_contrast",
                "lpips",
                "boundary_flicker",
                "grid_error",
                "interior_error",
            ]
        )
        detail = csv.writer(grid, delimiter="\t", lineterminator="\n")
        detail.writerow(
            ["weight", "axis", "phase_mod16", "pixels", "mean_abs_gradient_error_u8"]
        )
        for weight in sorted(cases, key=float):
            es = {}
            widths = []
            lp = []
            square = product = 0
            phase = np.zeros((2, 16, 2))
            for i, spec in enumerate(specs):
                name = f"clip-{i}.npz"
                with np.load(cases[weight] / name) as f:
                    truth, output = f["original"], f["frames"]
                with np.load(cases["0"] / name) as f:
                    assert np.array_equal(f["original"], truth)
                origin = tuple(
                    round(v * u) for v, u in zip(spec["relative_box"][:2], (1024, 576))
                )
                for k, v in sequence_errors(truth, output, origin).items():
                    es[k] = es.get(k, 0) + v
                widths.extend(measure(luminance(output), select_edges(truth))[0])
                registered = evaluate(truth, output)
                product += registered["edge_dot"]
                square += registered["edge_energy"]
                phase += phases(truth, output, origin)
                for start in range(0, len(truth), 16):
                    lp.extend(
                        perceptual(
                            tensor(truth[start : start + 16]),
                            tensor(output[start : start + 16]),
                            normalize=True,
                        )
                        .flatten()
                        .cpu()
                        .tolist()
                    )
            values = [
                10 * np.log10(es["motion_n"] * 255**2 / es["motion_sse"]),
                np.median(widths),
                product / square,
                np.mean(lp),
                np.sqrt(es["boundary_time_sse"] / es["boundary_time_n"]),
                es["grid_error"] / es["grid_n"],
                es["interior_error"] / es["interior_n"],
            ]
            rows.writerow([weight, *[round(v, 7) for v in values]])
            for direction, totals in zip(("y", "x"), phase):
                for index, (total, count) in enumerate(totals):
                    detail.writerow(
                        [weight, direction, index, int(count), round(total / count, 7)]
                    )
            print(weight, values, flush=True)


if __name__ == "__main__":
    main()
