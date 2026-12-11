"""Overlapping pixel-domain wavelet measurements at a fixed 2048-BF16 total budget.

384 displacement components are unchanged. The residual is encoded in the pixel domain.
All locations are transmitted as losslessly compressed integer bytes, one numeric BF16 per byte.
"""

import zlib
import numpy as np
import torch
from torch.nn import functional as F

DB4 = [
    -0.010597401785069032,
    0.0328830116668852,
    0.030841381835560764,
    -0.18703481171909309,
    -0.027983769416859854,
    0.6308807679298587,
    0.7148465705529154,
    0.2303778133088965,
]
HAAR = [2**-0.5, 2**-0.5]


def axis_transform(x, axis, coeffs, invert):
    a = x.transpose(axis, -1)
    lo = torch.tensor(coeffs, device=a.device)
    hi = lo.flip(0) * torch.where(
        torch.arange(len(lo), device=x.device) % 2 == 0, 1, -1
    )
    if invert:
        u, v = a.chunk(2, -1)
        out = torch.zeros_like(a)
        for k in range(len(lo)):
            out[..., k % 2 :: 2] += torch.roll(u * lo[k] + v * hi[k], k // 2, -1)
    else:
        u = torch.zeros_like(a[..., ::2])
        v = torch.zeros_like(u)
        for k in range(len(lo)):
            t = torch.roll(a[..., k % 2 :: 2], -(k // 2), -1)
            u += t * lo[k]
            v += t * hi[k]
        out = torch.cat((u, v), -1)
    return out.transpose(axis, -1)


def transform(x, coeffs=DB4, inverse=False):
    a = x.contiguous().clone()
    h, w = x.shape[-2:]
    levels = []
    while h % 2 == 0 and w % 2 == 0 and min(h, w) >= 8:
        levels.append((h, w))
        h //= 2
        w //= 2
    for h, w in levels[::-1] if inverse else levels:
        z = a[..., :h, :w]
        for dim in (-2, -1) if inverse else (-1, -2):
            z = axis_transform(z, dim, coeffs, inverse)
        a[..., :h, :w] = z
    return a


def tc(x, inverse=False):
    t = x.new_tensor(
        [
            [0.5, 0.5, 0.5, 0.5],
            [0.6532815, 0.27059805, -0.27059805, -0.6532815],
            [0.5, -0.5, -0.5, 0.5],
            [0.27059805, -0.6532815, 0.6532815, -0.27059805],
        ]
    )
    c = F.normalize(
        x.new_tensor([[1.0, 1.0, 1.0], [1.0, 0.0, -1.0], [1.0, -2.0, 1.0]]), dim=1
    )
    return torch.einsum(
        "it,jc,tchw->ijhw", t.T if inverse else t, c.T if inverse else c, x
    )


def address_bytes(ids):
    delta = np.diff(np.r_[0, ids]).astype(np.uint32)
    # Variable-length positive gaps. The decoder only sees these bytes and the values.
    pieces = bytearray()
    for d in delta.tolist():
        while d >= 128:
            pieces.append(128 + (d % 128))
            d //= 128
        pieces.append(d)
    return zlib.compress(pieces, 3)


def read_ids(data):
    ids = []
    total = v = shift = 0
    for b in zlib.decompress(data):
        v |= (b & 127) << shift
        if b < 128:
            total += v
            ids.append(total)
            v = shift = 0
        else:
            shift += 7
    if shift:
        raise ValueError("incomplete residual address")
    return ids


class WaveInnovation:
    def __init__(self, kind="db4"):
        self.coeffs = DB4 if kind == "db4" else HAAR

    def encode(self, residual, budget):
        co = transform(tc(residual), self.coeffs).flatten()
        rank = co.abs().topk(min(budget, len(co))).indices.cpu().numpy()
        low, high = 0, len(rank)
        best = None
        while low <= high:
            k = (low + high) // 2
            ids = np.sort(rank[:k])
            addr = address_bytes(ids)
            size = 4 + len(addr) + len(ids)
            if size <= budget:
                best = (ids, addr)
                low = k + 1
            else:
                high = k - 1
        ids, addr = best
        packet = torch.zeros(budget, dtype=torch.bfloat16, device=residual.device)
        header = [len(ids) // 256, len(ids) % 256, len(addr) // 256, len(addr) % 256]
        packet[:4] = packet.new_tensor(header)
        packet[4 : 4 + len(addr)] = packet.new_tensor(list(addr))
        packet[4 + len(addr) : 4 + len(addr) + len(ids)] = co[ids].bfloat16()
        return packet

    def decode(self, token, shape):
        a, b, c, d = map(int, token[:4].tolist())
        n = 256 * a + b
        m = 256 * c + d
        ids = read_ids(bytes(token[4 : 4 + m].byte().tolist()))
        if len(ids) != n or 4 + m + n > len(token):
            raise ValueError("invalid wave packet")
        coeffs = token.new_zeros(shape, dtype=torch.float32)
        coeffs.flatten()[ids] = token[4 + m : 4 + m + n].float()
        return tc(transform(coeffs, self.coeffs, inverse=True), inverse=True)


def eval_wave(root, cache, idx, out):
    from score_sharp_packet import DisplayCodec, rgba
    from shiyan_video.motion_token import MotionPacket
    from pathlib import Path
    import json

    root, cache, out = map(Path, (root, cache, out))
    out.mkdir()
    c = torch.load(cache / f"clip-{idx}.pt", map_location="cpu", weights_only=True)
    codec = DisplayCodec(cache / "decoder.pt", "cuda")
    grids = c["truth"].cuda()
    spec = c["spec"]
    gt = c["target"].reshape(-1, 4, *c["target"].shape[1:]).cuda().float() / 255
    h, w = gt.shape[-2:]
    x, y, r, b = spec["relative_box"]
    sl = (slice(round(y * h), round(b * h)), slice(round(x * w), round(r * w)))
    sample = gt[0, :, :, :64, :64].contiguous()
    for filt in (HAAR, DB4):
        assert (
            tc(transform(transform(tc(sample), filt), filt, True), True) - sample
        ).abs().max() < 2e-5
    codecs = {name: WaveInnovation(name) for name in ("haar", "db4")}
    totals = {k: [0.0, 0, 0.0] for k in codecs}
    crops = {k: [] for k in codecs}
    for j in range(1, len(grids)):
        prev = grids[j - 1 : j]
        older = grids[j - 2 : j - 1] if j >= 2 else torch.zeros_like(prev)
        layout = MotionPacket(prev, older, codec.codec)
        shift = layout._match(gt[j : j + 1]).flatten().bfloat16()

        def anchor(v):
            z = layout._anchor(v[None].float())
            return codec.codec.decode_blocks(z[:, None])[0][0].float()

        base = anchor(shift)
        for name, model in codecs.items():
            packet = torch.cat(
                [shift, model.encode(gt[j] - base, 2048 - len(shift))]
            ).contiguous()
            assert packet.numel() * packet.element_size() == 4096
            wire = packet.view(torch.uint16).cpu().numpy().astype("<u2").tobytes()
            (out / f"{name}-{j:02d}.bin").write_bytes(wire)
            tok = (
                torch.from_numpy(np.frombuffer(wire, "<u2").copy())
                .view(torch.bfloat16)
                .cuda()
            )
            result = anchor(tok[: len(shift)]) + model.decode(
                tok[len(shift) :], base.shape
            )
            z = codec.codec.encode_blocks(result[None])[0][0]
            img = codec.decode(z)
            err = (img - gt[j]).square().mean(1)
            m = (gt[j].mean(1).diff(dim=0).abs() >= 5 / 255)[:, sl[0], sl[1]]
            totals[name][0] += err[1:, sl[0], sl[1]][m].double().sum().item()
            totals[name][1] += m.sum().item()
            totals[name][2] += err.mean().item()
            crops[name].append(rgba(img)[:, sl[0], sl[1]])
    scores = {}
    for k, (sq, n, full) in totals.items():
        scores[k] = {
            "hand_motion": -10 * np.log10(sq / n),
            "full": -10 * np.log10(full / (len(gt) - 1)),
        }
        np.savez_compressed(out / f"{k}.npz", frames=np.concatenate(crops[k]))
    print(scores, flush=True)
    (out / "metrics.json").write_text(json.dumps(scores))


if __name__ == "__main__":
    import sys

    with torch.inference_mode():
        eval_wave(sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4])
