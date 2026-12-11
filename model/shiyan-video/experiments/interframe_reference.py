"""Discrete equal-byte benchmark, including packet sizes and history bootstrap settings.

The receiver reconstructs the warm packet deterministically by encoding the shared previous
frame alone, never using the current frames. Only the four packets and header cross the boundary.
"""

import argparse
import json
import struct
from fractions import Fraction
from pathlib import Path
import av
import numpy as np
import torch
from score_sharp_packet import DisplayCodec, rgba


def encode(frames, qp, name):
    enc = av.CodecContext.create(name, "w")
    enc.width = frames.shape[2]
    enc.height = frames.shape[1]
    enc.pix_fmt = "yuv420p"
    enc.time_base = Fraction(1, 24)
    enc.thread_count = 1
    base = {"preset": "medium", "tune": "zerolatency", "qp": str(qp)}
    if name == "libx264":
        base["x264-params"] = (
            "bframes=0:rc-lookahead=0:keyint=256:min-keyint=256:scenecut=0:repeat-headers=1:threads=1"
        )
    else:
        base["x265-params"] = (
            f"qp={qp}:bframes=0:rc-lookahead=0:keyint=256:min-keyint=256:scenecut=0:repeat-headers=1:pools=none:frame-threads=1:wpp=0:log-level=error"
        )
    enc.options = base
    packets = []
    for n, img in enumerate(frames):
        f = av.VideoFrame.from_ndarray(np.ascontiguousarray(img), format="rgb24")
        f.pts = n
        packets.extend(enc.encode(f))
    packets.extend(enc.encode(None))
    assert len(packets) == len(frames)
    return [bytes(v) for v in packets]


def pack(history, targets, name):
    lo, hi = 0, 51
    best = None
    while lo <= hi:
        qp = (lo + hi) // 2
        packets = encode(np.concatenate((history[None], targets)), qp, name)
        parts = packets[1:]
        cost = 9 + sum(map(len, parts))
        if cost <= 4096:
            best = (qp, parts, cost, packets[0])
            hi = qp - 1
        else:
            lo = qp + 1
    if best is None:
        raise ValueError("budget exhausted")
    qp, parts, cost, first = best
    if first != encode(history[None], qp, name)[0]:
        raise ValueError("history cannot be reconstructed independently")
    return (struct.pack("<B4H", qp, *map(len, parts)) + b"".join(parts)).ljust(
        4096, b"\0"
    ), cost


def receive(history, wire, name):
    qp, *sizes = struct.unpack("<B4H", wire[:9])
    ds = av.CodecContext.create("h264" if name == "libx264" else "hevc", "r")
    frames = ds.decode(av.Packet(encode(history[None], qp, name)[0]))
    pos = 9
    for size in sizes:
        frames.extend(ds.decode(av.Packet(wire[pos : pos + size])))
        pos += size
    frames.extend(ds.decode(None))
    assert len(frames) == 5 and pos <= len(wire) == 4096
    return np.stack([f.to_ndarray(format="rgb24") for f in frames[1:]])


def run(cache, index, out, name):
    d = DisplayCodec(cache / "decoder.pt", "cuda")
    c = torch.load(cache / f"clip-{index}.pt", map_location="cpu", weights_only=True)
    src = c["target"].permute(0, 2, 3, 1).numpy()
    h, w = src.shape[1:3]
    x, y, r, b = c["spec"]["relative_box"]
    sy = slice(round(y * h), round(b * h))
    sx = slice(round(x * w), round(r * w))
    e, n, full = 0.0, 0, 0.0
    crops = []
    sizes = []
    for j in range(1, len(c["truth"])):
        hist = rgba(d.decode(c["truth"][j - 1 : j], False))[-1]
        gt = src[4 * j : 4 * j + 4]
        packet, cost = pack(hist, gt, name)
        (out / f"{j:02d}.bin").write_bytes(packet)
        pred = d.project(receive(hist, packet, name))
        truth = torch.from_numpy(gt.copy()).cuda().permute(0, 3, 1, 2).float() / 255
        err = (pred - truth).square().mean(1)
        mask = (truth.mean(1).diff(dim=0).abs() >= 5 / 255)[:, sy, sx]
        e += err[1:, sy, sx][mask].double().sum().item()
        n += mask.sum().item()
        full += err.mean().item()
        crops.append(rgba(pred)[:, sy, sx])
        sizes.append(cost)
    res = dict(
        hand_motion=-10 * np.log10(e / n),
        full=-10 * np.log10(full / 17),
        mean_bytes=np.mean(sizes),
        max_bytes=max(sizes),
        pixels=n,
    )
    np.savez_compressed(out / "hand.npz", frames=np.concatenate(crops))
    print(json.dumps(res), flush=True)
    (out / "result.json").write_text(json.dumps(res))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cache", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("index", type=int)
    p.add_argument("name", choices=["libx264", "libx265"])
    a = p.parse_args()
    a.out.mkdir()
    torch.set_num_threads(2)
    with torch.no_grad():
        run(a.cache, a.index, a.out, a.name)
