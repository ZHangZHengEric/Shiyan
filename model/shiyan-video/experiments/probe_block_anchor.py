"""Isolate first-frame appearance and within-block motion using fixed reconstructions."""

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np


def estimate_map(matcher, current, anchor, coords):
    flow = matcher.calc(
        cv2.cvtColor(current, cv2.COLOR_RGB2GRAY),
        cv2.cvtColor(anchor, cv2.COLOR_RGB2GRAY),
        None,
    )
    return coords + flow


def warp(rgb, maps):
    return cv2.remap(rgb, maps, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    a.out.mkdir(exist_ok=True)
    matcher = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    cv2.setNumThreads(1)
    rows = {}
    for i in range(3):
        with np.load(a.source / f"clip-{i}.npz") as clip:
            gt, base, codec = (clip[k] for k in ("original", "frames", "codec"))
        _, h, w, _ = gt.shape
        xy = np.stack(np.meshgrid(np.arange(w), np.arange(h)), -1).astype("f")
        scores = {}
        panels = {}
        for j in range(0, len(gt), 4):
            # All metrics exclude the first frame, even for methods that receive the anchor.
            for t in range(j + 1, j + 4):
                estimated = estimate_map(matcher, base[t], base[j], xy)
                target_map = estimate_map(matcher, gt[t], gt[j], xy)
                rough = warp(base[j], estimated)
                sharp = warp(codec[j], estimated)
                revised = np.clip(
                    base[t].astype("f") + sharp.astype("f") - rough, 0, 255
                ).astype("u1")
                outputs = dict(
                    base=base[t],
                    codec=codec[t],
                    predicted_anchor=rough,
                    true_anchor=sharp,
                    true_anchor_correction=revised,
                    true_anchor_target_flow=warp(codec[j], target_map),
                )
                mask = (
                    np.abs(gt[t].astype("f").mean(-1) - gt[t - 1].astype("f").mean(-1))
                    >= 5
                )
                texture = cv2.Sobel(
                    cv2.cvtColor(gt[t], cv2.COLOR_RGB2GRAY), cv2.CV_32F, 1, 0, ksize=1
                )
                texture_y = cv2.Sobel(
                    cv2.cvtColor(gt[t], cv2.COLOR_RGB2GRAY), cv2.CV_32F, 0, 1, ksize=1
                )
                high = mask & (np.hypot(texture, texture_y) >= 16)
                for k, out in outputs.items():
                    err = np.square(out.astype("f") - gt[t]).mean(-1)
                    s = scores.setdefault(k, np.zeros(4))
                    s += np.array(
                        [
                            err[mask].sum(dtype="d"),
                            mask.sum(),
                            err[high].sum(dtype="d"),
                            high.sum(),
                        ]
                    )
                    if t % 4 == 1:
                        anchor = (
                            base[j] if k in ("base", "predicted_anchor") else codec[j]
                        )
                        panels.setdefault(k, []).append(anchor)
                    panels[k].append(out)
        for k, v in scores.items():
            rows.setdefault(k, []).append(v)
        if i == 0:
            np.savez_compressed(
                a.out / "anchor-clip.npz",
                original=gt,
                **{k: np.stack(v) for k, v in panels.items()},
            )
    with (a.out / "anchor.tsv").open("w") as f:
        csvout = csv.writer(f, delimiter="\t", lineterminator="\n")
        csvout.writerow(
            [
                "method",
                "clip",
                "motion_pixels",
                "motion_psnr_db",
                "motion_edge_pixels",
                "motion_edge_psnr_db",
            ]
        )
        for k, clips in rows.items():
            for label, values in [("ALL", np.sum(clips, axis=0)), *enumerate(clips)]:
                e, n, ee, nn = values
                csvout.writerow(
                    [
                        k,
                        label,
                        int(n),
                        round(10 * np.log10(255**2 * n / e), 5),
                        int(nn),
                        round(10 * np.log10(255**2 * nn / ee), 5),
                    ]
                )


if __name__ == "__main__":
    main()
