"""Continuous sparse motion patches. The decoder only sees a fixed-size packet and history."""

import cv2
import numpy as np

FRAME_BUDGET = 512


def gray(im):
    return np.ascontiguousarray(cv2.cvtColor(im, cv2.COLOR_RGB2GRAY))


def coords(h, w):
    yy, xx = np.indices((h, w), np.float32)
    return np.dstack((xx, yy))


def warp(ref, flow, origin=(0, 0)):
    h, w = flow.shape[:2]
    xy = coords(h, w) + np.asarray(origin, np.float32) + flow
    return cv2.remap(ref, xy, None, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def windows(activity):
    h, w = activity.shape
    by, bx = (h + 7) // 8, (w + 7) // 8
    small = cv2.resize(activity, (bx, by), interpolation=cv2.INTER_AREA)
    peak = np.quantile(small, 0.995)
    if peak < 0.8:
        return [(0, 0, bx, by)]
    threshold = max(2.0, peak * 0.065)
    mask = cv2.dilate((small > threshold).astype("uint8"), np.ones((3, 3), "uint8"))
    keep = np.argwhere(mask)
    if not len(keep):
        return [(0, 0, bx, by)]

    def bbox(points):
        y, x = points.min(0)
        y1, x1 = points.max(0) + 1
        return (int(x), int(y), int(x1), int(y1))

    def area(rect):
        return (rect[2] - rect[0]) * (rect[3] - rect[1])

    leaves = [keep]
    for _ in range(3):
        best = None
        for i, pts in enumerate(leaves):
            base = area(bbox(pts))
            if len(pts) < 55:
                continue
            for axis in (0, 1):
                for v in np.unique(
                    np.quantile(
                        pts[:, axis], [0.15, 0.3, 0.45, 0.6, 0.75, 0.85]
                    ).astype(int)
                ):
                    left, right = pts[pts[:, axis] < v], pts[pts[:, axis] >= v]
                    if min(len(left), len(right)) < 9:
                        continue
                    gain = base - area(bbox(left)) - area(bbox(right)) - 22
                    if gain > 0 and (best is None or gain > best[0]):
                        best = (gain, i, left, right)
        if best is None:
            break
        _, i, left, right = best
        leaves[i : i + 1] = [left, right]
    return [bbox(p) for p in leaves]


def grids(rects, activity, node_count):
    weights = []
    for x, y, r, b in rects:
        p = activity[y * 8 : b * 8, x * 8 : r * 8]
        weights.append(float(np.sqrt(np.maximum(p - 1, 0)).sum()) + 1)
    weights = np.array(weights)
    plans = []
    remaining = node_count
    for i, (x, y, r, b) in enumerate(rects):
        allowance = max(4, round(remaining * weights[i] / weights[i:].sum()))
        allowance = min(allowance, remaining - 4 * (len(rects) - i - 1))
        ratio = (r - x) / (b - y)
        ny = max(2, min(allowance // 2, round(np.sqrt(allowance / ratio))))
        nx = max(2, allowance // ny)
        plans.append((ny, nx))
        remaining -= ny * nx
    return plans


def quant(values):
    # Round to BF16 before the encoder performs any closed-loop prediction.
    arr = np.asarray(values, dtype="<f4").copy()
    bits = arr.view("<u4")
    bits[:] = ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16) << 16
    return arr


def pack_bits(token):
    return (np.asarray(token, "<f4").view("<u4") >> 16).astype("<u2").tobytes()


def unpack_bits(payload):
    return (np.frombuffer(payload, "<u2").astype("<u4") << 16).view("<f4")


class SharpMotion:
    def __init__(self, multi=False, refresh=0):
        self.multi = multi
        self.refresh = refresh
        self.dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)

    def decode_frame(self, token, refs):
        count = int(token[0])
        assert 1 <= count <= 4 and len(token) == FRAME_BUDGET
        image = refs[0].copy()
        offset = 1
        for _ in range(count):
            x, y, r, b, ny, nx = token[offset : offset + 6].astype(int)
            offset += 6
            x, y, r, b = (
                x * 8,
                y * 8,
                min(r * 8, image.shape[1]),
                min(b * 8, image.shape[0]),
            )
            n = ny * nx
            lanes = 3 if self.multi else 2
            samples = token[offset : offset + lanes * n].reshape(ny, nx, lanes)
            offset += lanes * n
            size = (r - x, b - y)
            if not self.multi:
                field = cv2.resize(
                    samples[:, :, :2], size, interpolation=cv2.INTER_LINEAR
                )
                image[y:b, x:r] = warp(refs[0], field, (x, y))
                continue
            # Interpolate displacements within each source. Select one source per pixel.
            ids = samples[:, :, 2].astype(int)
            scores = np.stack(
                [cv2.resize((ids == i).astype("f"), size) for i in range(len(refs))]
            )
            choices = scores.argmax(0)
            for i, ref in enumerate(refs):
                if not np.any(ids == i):
                    continue
                uv = samples[:, :, :2] * (ids == i)[:, :, None]
                field = cv2.resize(uv, size) / scores[i].clip(0.001)[:, :, None]
                proposal = warp(ref, field, (x, y))
                take = choices == i
                image[y:b, x:r][take] = proposal[take]
        if self.refresh:
            image = self.apply_refresh(image, token[offset:])
        return image

    @staticmethod
    def apply_refresh(base, data):
        # Smooth overlapping anisotropic residuals have no common grid phase.
        dst = base.astype("f")
        count = int(data[0]) if len(data) else 0
        for x, y, sx, sy, r, g, b in data[1 : 1 + 7 * count].reshape(-1, 7):
            x, y = x * 4, y * 4
            x0 = max(0, int(x - 3 * sx))
            x1 = min(dst.shape[1], int(x + 3 * sx) + 1)
            y0 = max(0, int(y - 3 * sy))
            y1 = min(dst.shape[0], int(y + 3 * sy) + 1)
            yy, xx = np.ogrid[y0:y1, x0:x1]
            weight = np.exp(-0.5 * (((xx - x) / sx) ** 2 + ((yy - y) / sy) ** 2))
            dst[y0:y1, x0:x1] += weight[:, :, None] * [r, g, b]
        return np.uint8(dst.clip(0, 255).round())

    def encode_frame(self, target, refs):
        activity = np.abs(target.astype("f") - refs[0]).mean(2)
        rects = windows(activity)
        lanes = 3 if self.multi else 2
        plans = grids(
            rects, activity, (FRAME_BUDGET - self.refresh - 1 - 6 * len(rects)) // lanes
        )
        token = [float(len(rects))]
        tg = gray(target)
        fields = []
        errors = []
        for ref in refs:
            flow = self.dis.calc(tg, gray(ref), None)
            fields.append(flow)
            sample = warp(ref, flow)
            errors.append(np.abs(sample.astype("f") - target).mean(2))
        for rect, (ny, nx) in zip(rects, plans):
            x, y, r, b = rect
            sl = (slice(y * 8, b * 8), slice(x * 8, r * 8))
            imp = (activity[sl] + 3).clip(3, 120)
            weight = cv2.resize(imp, (nx, ny), interpolation=cv2.INTER_AREA).clip(0.01)
            uv = [
                cv2.resize(
                    f[sl] * imp[:, :, None], (nx, ny), interpolation=cv2.INTER_AREA
                )
                / weight[:, :, None]
                for f in fields
            ]
            if self.multi:
                costs = [
                    cv2.resize(e[sl] * imp, (nx, ny), interpolation=cv2.INTER_AREA)
                    / weight
                    + i * 0.15
                    for i, e in enumerate(errors)
                ]
                ids = np.argmin(costs, axis=0)
                best = np.take_along_axis(np.stack(uv), ids[None, :, :, None], 0)[0]
                values = np.dstack((best, ids))
            else:
                values = uv[0]
            token.extend((*rect, ny, nx))
            token.extend(values.ravel())
        token = quant(np.asarray(token, "f"))
        offset = len(token)
        token = np.pad(token, (0, FRAME_BUDGET - offset))
        if self.refresh:
            base = self.decode_frame(token, refs)
            residual = target.astype("f") - base
            records = []
            for _ in range((FRAME_BUDGET - offset - 1) // 7):
                best = None
                for sigma in (2.5, 5.0, 10.0, 20.0):
                    z = cv2.GaussianBlur(residual, (0, 0), sigma)[::4, ::4]
                    e = (z * z).sum(2) * sigma**2
                    iy, ix = np.unravel_index(e.argmax(), e.shape)
                    if best is None or e[iy, ix] > best[0]:
                        best = (e[iy, ix], iy, ix, sigma, z[iy, ix].copy())
                _, iy, ix, s, amp = best
                rec = quant([ix, iy, s, s, *(amp * 1.8)])
                records.extend(rec)
                y, x = int(iy * 4), int(ix * 4)
                y0 = max(0, int(y - 3 * s))
                y1 = min(target.shape[0], int(y + 3 * s) + 1)
                x0 = max(0, int(x - 3 * s))
                x1 = min(target.shape[1], int(x + 3 * s) + 1)
                yy, xx = np.ogrid[y0:y1, x0:x1]
                residual[y0:y1, x0:x1] -= (
                    np.exp(-0.5 * (((xx - x) / s) ** 2 + ((yy - y) / s) ** 2))[
                        :, :, None
                    ]
                    * rec[-3:]
                )
            token[offset] = len(records) // 7
            token[offset + 1 : offset + 1 + len(records)] = records
        return pack_bits(token)

    def refs(self, history, recent):
        primary = recent[-1] if recent else history[-1]
        if not self.multi:
            return [primary]
        return (
            [primary, history[-1], history[max(0, len(history) - 8)], history[0]]
            if recent
            else [
                primary,
                history[max(0, len(history) - 4)],
                history[max(0, len(history) - 8)],
                history[0],
            ]
        )

    def encode(self, gt, history, *, sequential=True):
        parts = []
        recent = []
        for frame in gt:
            refs = self.refs(history, recent if sequential else [])
            packet = self.encode_frame(frame, refs)
            recent.append(self.decode_frame(unpack_bits(packet), refs))
            parts.append(packet)
        return b"".join(parts)

    def decode(self, packet, history, *, sequential=True):
        assert len(packet) == 4096
        result = []
        for v in unpack_bits(packet).reshape(4, 512):
            refs = self.refs(history, result if sequential else [])
            result.append(self.decode_frame(v, refs))
        return np.stack(result)
