import argparse
import json
import time
from pathlib import Path
import numpy as np
import torch
import cv2
from sharp_packet import SharpMotion
from shiyan_video.spatial_codec import FrameSpatialCodec
from shiyan_video.motion_decoder import GridDetailDecoder
from shiyan_video.reconstruction import OverlapRepair


def rgba(x):
    return x.permute(0, 2, 3, 1).clamp(0, 1).mul(255).round().byte().cpu().numpy()


class DisplayCodec:
    def __init__(self, decoder, device):
        d = torch.load(decoder, map_location="cpu", weights_only=True)
        self.device = device
        self.codec = FrameSpatialCodec(d["basis"]).to(device).eval()
        self.refine = OverlapRepair(256)
        self.refine.grid_detail = GridDetailDecoder()
        self.refine.load_state_dict(d["repair"])
        self.refine.to(device).eval()

    def decode(self, grid, repair=True):
        with torch.autocast("cuda", torch.bfloat16, enabled=self.device == "cuda"):
            z = grid.to(self.device)
            rgb = self.codec.decode_blocks(z[:, None])[0].flatten(0, 1).float()
            if repair:
                rgb = self.refine(
                    z.permute(0, 3, 1, 2).reshape(-1, 256, *z.shape[1:3]), rgb
                )
        return rgb.clamp(0, 1)

    def project(self, pixels):
        t = (
            torch.as_tensor(pixels, device=self.device).float().permute(0, 3, 1, 2)
            / 255
        )
        z = self.codec.encode_blocks(t[None])[0][0]
        return self.decode(z)


def eval_clip(c, codec, alg, mode, out):
    original = c["target"].permute(0, 2, 3, 1).numpy()
    h, w = original.shape[1:3]
    x, y, x2, y2 = c["spec"]["relative_box"]
    sl = (slice(round(y * h), round(y2 * h)), slice(round(x * w), round(x2 * w)))
    history = []
    frames = []
    refs = []
    total_time = 0
    for j, truth in enumerate(c["truth"]):
        gt = original[j * 4 : j * 4 + 4]
        if j:
            t = time.perf_counter()
            payload = alg.encode(gt, history, sequential=mode != "block")
            assert len(payload) == 4096
            recon = alg.decode(payload, history, sequential=mode != "block")
            total_time += time.perf_counter() - t
            images = codec.project(recon)
            active = (
                torch.as_tensor(gt.copy(), device=codec.device)
                .float()
                .mean(-1)
                .diff(dim=0)
                .abs()
                >= 5.0
            )
            errors = (
                (
                    images.permute(0, 2, 3, 1)
                    - torch.as_tensor(gt.copy(), device=codec.device).float() / 255
                )
                .square()
                .mean(-1)
            )
            m = active[:, sl[0], sl[1]]
            refs.append(
                [
                    float(errors[1:, sl[0], sl[1]][m].double().sum()),
                    int(m.sum()),
                    float(errors.mean()),
                ]
            )
            frames.extend(rgba(images)[:, sl[0], sl[1]])
            with (out / "packets.bin").open("ab") as f:
                f.write(payload)
        history.extend(rgba(codec.decode(truth[None], False)))
    np.savez_compressed(out / "hand.npz", frames=np.stack(frames))
    a = np.array(refs)
    (out / "result.json").write_text(
        json.dumps(
            dict(
                spec=c["spec"],
                mode=mode,
                blocks=len(refs),
                db=float(-10 * np.log10(a[:, 0].sum() / a[:, 1].sum())),
                moving_pixels=int(a[:, 1].sum()),
                full_db=float(-10 * np.log10(a[:, 2].mean())),
                seconds=total_time,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cache", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument(
        "mode", choices=["block", "sequential", "multi", "refresh", "multi_refresh"]
    )
    p.add_argument("--clip", type=int, required=True)
    a = p.parse_args()
    cv2.setNumThreads(2)
    torch.set_num_threads(2)
    a.out.mkdir(parents=True, exist_ok=False)
    c = torch.load(a.cache / f"clip-{a.clip}.pt", weights_only=True, map_location="cpu")
    with torch.inference_mode():
        net = DisplayCodec(a.cache / "decoder.pt", "cuda")
        alg = SharpMotion(
            multi=a.mode.startswith("multi"), refresh=86 if "refresh" in a.mode else 0
        )
        eval_clip(c, net, alg, a.mode, a.out)
    print((a.out / "result.json").read_text(), flush=True)
