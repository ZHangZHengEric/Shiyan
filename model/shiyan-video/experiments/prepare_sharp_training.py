"""Export paired readout inputs. RGB truth enters only the encoder and the training label."""

import argparse
from pathlib import Path
import numpy as np
import torch
from score_sharp_packet import DisplayCodec, rgba
from shiyan_video.motion_token import MotionPacket


def export_clip(c, codec, output):
    gt = c["target"].to("cuda").reshape(-1, 4, *c["target"].shape[1:])
    grids = c["truth"].to("cuda")
    pred = c["pred"].to("cuda")
    data = {k: [] for k in ("code", "held", "motion", "coarse", "head", "target")}
    for j in range(1, len(grids)):
        prev = grids[j - 1 : j]
        older = grids[j - 2 : j - 1] if j >= 2 else torch.zeros_like(prev)
        layout = MotionPacket(prev, older, codec.codec)
        token = layout.encode(grids[j : j + 1], gt[j : j + 1].float() / 255)
        # Match the prior training/evaluation. The backing packet is never reconstructed from the hand ROI.
        only = token.clone()
        only[:, layout.n_flow :] = 0
        data["code"].append(token[0].cpu().numpy())
        data["held"].append(rgba(codec.decode(prev, False)))
        data["motion"].append(rgba(codec.decode(layout.decode(only))))
        data["coarse"].append(rgba(codec.decode(layout.decode(token))))
        data["head"].append(rgba(codec.decode(pred[j : j + 1])))
        data["target"].append(gt[j].permute(0, 2, 3, 1).cpu().numpy())
    output.mkdir()
    for k, values in data.items():
        np.save(output / (k + ".npy"), np.asarray(values))
    import json

    (output / "spec.json").write_text(json.dumps(c["spec"]))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cache", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("index", type=int)
    a = p.parse_args()
    torch.set_num_threads(2)
    with torch.inference_mode():
        codec = DisplayCodec(a.cache / "decoder.pt", "cuda")
        c = torch.load(
            a.cache / f"clip-{a.index}.pt", weights_only=True, map_location="cpu"
        )
        export_clip(c, codec, a.output)
