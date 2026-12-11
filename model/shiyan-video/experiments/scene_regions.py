"""Select an encoder-transmitted active region without annotations."""

import numpy as np
import cv2

CANON = (272, 240)


def region_box(prev, current):
    h, w = prev.shape[:2]
    last = prev.astype(np.int16)
    # A single outlying pixel should not cause the box to occupy the whole frame.
    d = np.max([np.abs(f.astype(np.int16) - last).mean(2) for f in current], axis=0)
    nrows, ncols = (h + 7) // 8, (w + 7) // 8
    act = cv2.resize(
        np.maximum(d - 4, 0).astype("f") ** 1.5,
        (ncols, nrows),
        interpolation=cv2.INTER_AREA,
    )
    mask = act > max(2.0, float(np.quantile(act, 0.99)) * 0.028)
    mass = act * mask
    if mass.sum() < 3:
        return (0, 0, w, h)

    def bounds(a):
        v = np.cumsum(a, dtype=np.float64)
        return (
            int(np.searchsorted(v, 0.006 * v[-1])),
            int(np.searchsorted(v, 0.994 * v[-1])) + 1,
        )

    y, b = bounds(mass.sum(1))
    x, r = bounds(mass.sum(0))
    return (
        max(0, (x - 2) * 8),
        max(0, (y - 2) * 8),
        min(w, (r + 2) * 8),
        min(h, (b + 2) * 8),
    )


def crop_frames(frames, box, shape=CANON):
    x, y, r, b = box
    return np.stack(
        [
            cv2.resize(
                np.ascontiguousarray(f[y:b, x:r]),
                shape,
                interpolation=cv2.INTER_AREA
                if (r - x) * (b - y) > shape[0] * shape[1]
                else cv2.INTER_CUBIC,
            )
            for f in frames
        ]
    )


def detail_region(frames):
    h, w = frames.shape[1:3]
    delta = np.abs(frames[1:].astype("i2") - frames[:-1].astype("i2")).mean((0, 3))
    side = max(32, round(min(h, w) * 0.25))
    scores = cv2.boxFilter(delta, -1, (side, side), normalize=False)
    scores[: side // 2] = 0
    scores[-side // 2 :] = 0
    scores[:, : side // 2] = 0
    scores[:, -side // 2 :] = 0
    y, x = np.unravel_index(scores.argmax(), scores.shape)
    return [
        (x - side // 2) / w,
        (y - side // 2) / h,
        (x + side - side // 2) / w,
        (y + side - side // 2) / h,
    ]
