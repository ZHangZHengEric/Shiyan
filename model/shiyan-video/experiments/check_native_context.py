"""Replay identical conditions at multiple native spatial extents and compare only shared central pixels."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from native_detail_synthesis import NativeDetailHead
from score_sharp_packet import DisplayCodec, rgba
from train_native_texture import gpu, prepare


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ["root", "manifest", "base", "weights", "out"]:
        p.add_argument(key, type=Path)
    a = p.parse_args()
    a.out.mkdir(exist_ok=True)
    dc = DisplayCodec(a.root.parent / "cache/decoder.pt", "cuda")
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    data, indices, specs = prepare(a.root, a.manifest, a.base, dc, False)
    checkpoint = torch.load(a.weights, map_location="cpu", weights_only=True)
    net = NativeDetailHead(
        checkpoint.get("packet_read", "raw"), checkpoint.get("normalize_output", False)
    ).cuda()
    net.load_state_dict(checkpoint["model"])
    results = []
    for pi, ix in enumerate(indices):
        for k in (ix[0], ix[9], ix[-1]):
            it = data[k]
            z = gpu(it["z"])[None].float()
            h = gpu(it["hist"])[None].float()
            code = gpu(it["packet"])[None].float()
            global_scene = gpu(it["scene"])[None].float()
            noise = gpu(
                np.random.default_rng(257 + k // 17)
                .standard_normal((1, 32))
                .astype("f")
            )
            real = gpu(it["original"]).permute(0, 3, 1, 2).float() / 255

            def render(sx, sy, ex, ey):
                with torch.autocast("cuda", torch.bfloat16):
                    pred = net(
                        z[:, sy:ey, sx:ex],
                        h[:, sy:ey, sx:ex],
                        dc.codec.basis,
                        code,
                        global_scene,
                        z.new_tensor([[sx, sy]]),
                        noise,
                    )
                return dc.decode(pred), pred

            full, g = render(0, 0, 64, 36)
            base = dc.decode(z)
            xy = specs[pi]["relative_box"]
            hx = int((xy[0] + xy[2]) * 32)
            hy = int((xy[1] + xy[3]) * 18)
            for name, cx, cy in [("hand", hx, hy), ("wall", 16, 10), ("edge", 46, 24)]:
                cx = np.clip(cx, 2, 62)
                cy = np.clip(cy, 2, 34)
                sy0, sx0 = (cy - 2) * 16, (cx - 2) * 16
                roi = (
                    slice(None),
                    slice(None),
                    slice(sy0, sy0 + 64),
                    slice(sx0, sx0 + 64),
                )
                hand_gt = real[roi]
                ref = full[roi]
                initial = base[roi]
                row = {
                    "panel": pi,
                    "index": k,
                    "region": name,
                    "full_change_rms": float(
                        (ref - initial).square().mean().sqrt() * 255
                    ),
                    "full_error": float((ref - hand_gt).square().mean()),
                    "base_error": float((initial - hand_gt).square().mean()),
                    "margins": {},
                }
                for margin in (3, 6, 10, 16):
                    left = max(0, cx - 2 - margin)
                    right = min(64, cx + 2 + margin)
                    top = max(0, cy - 2 - margin)
                    bottom = min(36, cy + 2 + margin)
                    crop, _ = render(left, top, right, bottom)
                    part = crop[
                        :,
                        :,
                        sy0 - 16 * top : sy0 - 16 * top + 64,
                        sx0 - 16 * left : sx0 - 16 * left + 64,
                    ]
                    row["margins"][str(margin * 16)] = {
                        "vs_full_rms": float((part - ref).square().mean().sqrt() * 255),
                        "change_rms": float(
                            (part - initial).square().mean().sqrt() * 255
                        ),
                        "vs_true_mse": float((part - hand_gt).square().mean()),
                    }
                results.append(row)
            if k == ix[9]:
                np.savez_compressed(
                    a.out / f"panel-{pi}.npz",
                    original=rgba(real)[-1],
                    initial=rgba(base)[-1],
                    generated=rgba(full)[-1],
                )
    (a.out / "scores.json").write_text(json.dumps(results))
    print(
        "cases",
        len(results),
        "margin_rms",
        {
            m: np.mean([r["margins"][m]["vs_full_rms"] for r in results])
            for m in results[0]["margins"]
        },
        flush=True,
    )


if __name__ == "__main__":
    main()
