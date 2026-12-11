import argparse
import json
import math
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F
from region_codec import RegionCodec, SHAPE
from scene_regions import crop_frames, region_box
from score_sharp_packet import DisplayCodec, rgba


def prep_eval(cache, index, dc):
    c = torch.load(cache / f"clip-{index}.pt", map_location="cpu", weights_only=True)
    samples = []
    for j in range(1, len(c["truth"])):
        hist = rgba(dc.decode(c["truth"][j - 1 : j], False))
        gt = c["target"][4 * j : 4 * j + 4].permute(0, 2, 3, 1).numpy()
        box = region_box(hist[-1], gt)
        samples.append((hist, gt, box, crop_frames(np.concatenate((hist, gt)), box)))
    return c["spec"], samples


def to_net(data):
    return (
        torch.as_tensor(data, device="cuda")
        .permute(0, 1, 4, 2, 3)
        .reshape(len(data), 24, *SHAPE)
        .float()
        / 255
    )


def brightness_outside(hist, gt, box):
    x, y, r, b = box
    lum = (gt.astype("f") - hist[-1].astype("f")).mean(-1)
    total = lum.reshape(4, -1).sum(1) - lum[:, y:b, x:r].reshape(4, -1).sum(1)
    return total / max(1, lum.shape[1] * lum.shape[2] - (r - x) * (b - y)) / 255


def transmit(net, history, gt):
    box = region_box(history[-1], gt)
    packed = to_net(crop_frames(np.concatenate((history, gt)), box)[None])
    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
        latent = net.encoder(packed[:, :12], packed[:, 12:]).flatten()
    meta = np.concatenate((np.array(box) / 8, brightness_outside(history, gt, box)))
    token = torch.cat((latent.new_tensor(meta), latent)).bfloat16()
    if token.numel() != 2048:
        raise RuntimeError("incorrect token budget")
    return token.view(torch.uint16).cpu().numpy().astype("<u2").tobytes()


def receive(net, history, packet):
    if len(packet) != 4096:
        raise ValueError("invalid packet")
    v = (
        torch.from_numpy(np.frombuffer(packet, "<u2").copy())
        .cuda()
        .view(torch.bfloat16)
        .float()
    )
    x, y, r, b = (v[:4] * 8).round().int().cpu().tolist()
    h, w = history.shape[1:3]
    if not (0 <= x < r <= w and 0 <= y < b <= h):
        raise ValueError("invalid box")
    prev = (
        torch.from_numpy(crop_frames(history, (x, y, r, b)))
        .cuda()
        .permute(0, 3, 1, 2)
        .reshape(1, 12, *SHAPE)
        .float()
        / 255
    )
    with torch.autocast("cuda", torch.bfloat16):
        patch = net.decode(prev, v[8:].reshape(1, 8, 15, 17)).reshape(4, 3, *SHAPE)
    out = (
        (
            torch.from_numpy(history[-1]).cuda().permute(2, 0, 1)[None].float() / 255
            + v[4:8, None, None, None]
        )
        .expand(4, -1, -1, -1)
        .clone()
    )
    # Project only the *change* back to native size. This preserves unmodified texture at full resolution.
    delta = patch - prev[:, -3:].expand(4, -1, -1, -1)
    out[:, :, y:b, x:r] += F.interpolate(
        delta, size=(b - y, r - x), mode="bicubic", align_corners=False
    )
    out[:, :, y:b, x:r] -= v[4:8, None, None, None]
    return out


def eval_pack(net, items, dc, dest, send=transmit, decode_packet=receive):
    spec, samples = items
    outputs = []
    totals = np.zeros(5)
    with torch.no_grad():
        for hist, gt, box, _ in samples:
            packet = send(net, hist, gt)
            raw = decode_packet(net, hist, packet)
            z = dc.codec.encode_blocks(raw[None])[0][0]
            im = dc.decode(z)
            truth = torch.from_numpy(gt.copy()).cuda().permute(0, 3, 1, 2).float() / 255
            h, w = gt.shape[1:3]
            x, y, r, b = spec["relative_box"]
            sy = slice(round(y * h), round(b * h))
            sx = slice(round(x * w), round(r * w))
            e = (im - truth).square().mean(1)
            m = truth.mean(1).diff(dim=0).abs() >= 5 / 255
            roi = e[:, sy, sx]
            active = m[:, sy, sx]
            totals += (
                roi[1:][active].double().sum().item(),
                active.sum().item(),
                e.mean().item(),
                e[1:][m].double().sum().item(),
                m.sum().item(),
            )
            outputs.append(rgba(im)[:, sy, sx])
    np.savez_compressed(dest, frames=np.concatenate(outputs))
    return {
        "hand_motion": -10 * np.log10(totals[0] / totals[1]),
        "full": -10 * np.log10(totals[2] / len(samples)),
        "scene_motion": -10 * np.log10(totals[3] / totals[4]),
        "pixels": int(totals[1]),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument(
        "--training", choices=["one", "three", "other", "mix"], required=True
    )
    p.add_argument("--steps", type=int, default=4096)
    p.add_argument("--batch", type=int, default=6)
    p.add_argument("--width", type=int, default=32)
    p.add_argument("--max-samples", type=int, default=1400)
    p.add_argument("--init", type=Path)
    p.add_argument("--eval-cache", type=Path)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    a.root = a.root.resolve()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.manual_seed(125)
    rng = np.random.default_rng(2084)
    cache = a.root.parent / "cache"
    dc = DisplayCodec(cache / "decoder.pt", "cuda")
    with torch.no_grad():
        items = [prep_eval(cache, i, dc) for i in range(3)]
    samples = [
        s[-1] for _, rows in (items[:1] if a.training == "one" else items) for s in rows
    ]
    external = []
    if a.training in ("other", "mix"):
        paths = sorted((a.root / "region-data").glob("training-*/*.png"))
        if len(paths) < 80:
            raise ValueError("insufficient independent clips")
        # Load only compact cropped samples, with a bounded in-memory working set.
        subset = rng.choice(len(paths), min(len(paths), a.max_samples), replace=False)
        for i in subset:
            im = cv2.imread(str(paths[i]), cv2.IMREAD_COLOR)
            if im is None:
                continue
            external.append(im.reshape(8, *SHAPE, 3))
        (a.out / "sources.json").write_text(
            json.dumps([str(paths[i].relative_to(a.root)) for i in subset])
        )
    net = RegionCodec(a.width).cuda().to(memory_format=torch.channels_last)
    if a.init:
        net.load_state_dict(torch.load(a.init, weights_only=True, map_location="cpu"))
    optim = torch.optim.AdamW(net.parameters(), lr=3e-4, fused=True)
    start = time.monotonic()
    if a.eval_cache:
        with torch.no_grad():
            items = [
                prep_eval(a.eval_cache, i, dc)
                for i in range(len(list(a.eval_cache.glob("clip-*.pt"))))
            ]
    print(
        json.dumps(
            dict(
                params=sum(p.numel() for p in net.parameters()), external=len(external)
            )
        ),
        flush=True,
    )
    for step in range(1, a.steps + 1):
        net.train()
        batch = []
        for _ in range(a.batch):
            src = (
                external
                if a.training == "other"
                or (a.training == "mix" and rng.random() < 0.75)
                else samples
            )
            im = src[rng.integers(len(src))]
            if rng.random() < 0.5:
                im = im[:, :, ::-1]
            batch.append(im)
        x = to_net(np.stack(batch))
        prev, cur = x[:, :12], x[:, 12:]
        with torch.autocast("cuda", torch.bfloat16):
            rgb, code = net(prev, cur)
        err = (rgb.float() - cur).reshape(len(x), 4, 3, *SHAPE).square().mean(2)
        truth = cur.reshape(len(x), 4, 3, *SHAPE)
        active = truth.mean(2).diff(dim=1).abs() >= 5 / 255
        loss = err.mean() + 0.65 * (err[:, 1:] * active).sum() / active.sum().clamp_min(
            1
        )
        lr = (
            3e-4
            * min(1, step / 45)
            * (
                0.15
                + 0.85
                * (1 + math.cos(math.pi * max(step - 45, 0) / max(a.steps - 45, 1)))
                / 2
            )
        )
        optim.param_groups[0]["lr"] = lr
        optim.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        optim.step()
        if step % 32 == 0:
            print(
                json.dumps(
                    dict(
                        step=step,
                        loss=loss.item(),
                        lr=lr,
                        elapsed=time.monotonic() - start,
                    )
                ),
                flush=True,
            )
        if step in (256, 1024, 4096, a.steps):
            net.eval()
            scores = {
                str(i): eval_pack(net, item, dc, a.out / f"s{step}-clip{i}.npz")
                for i, item in enumerate(items)
            }
            print(json.dumps(dict(step=step, scores=scores)), flush=True)
            (a.out / f"s{step}.json").write_text(json.dumps(scores))
            torch.save(net.state_dict(), a.out / f"s{step}.pt")


if __name__ == "__main__":
    main()
