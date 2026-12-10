"""Measure how much of a real block's frame variation the learned regional linear map observes."""

import argparse
import json
from pathlib import Path

import torch
from shiyan_video.model import Config, DetailVideoCodec
from shiyan_video.reconstruction import RegionalFC2048, OverlapRepair
from shiyan_video.motion_decoder import GridDetailDecoder
from hand_reference import score_hand
from pretrain_visual import read_frames


def projected_grid(compressor, grid):
    """Keep the true block mean and only the temporal variation observable by the compressor."""
    b, h, w, _ = grid.shape
    ry, rx = (4, 2) if h > w else (2, 4)
    if h % ry or w % rx:
        raise ValueError("this diagnostic assumes non-overlapping equal-sized regions")
    gh, gw = h // ry, w // rx
    # T maps the four frame coefficients into the three differences used by the compressor.
    t = torch.tensor(
        [[-0.5, 0.5, 0.0, 0.0], [0.0, 0.0, -0.5, 0.5], [-0.25, -0.25, 0.25, 0.25]],
        dtype=torch.double,
    )
    projection = compressor.projection.d.weight.detach().double().reshape(128, 3, 256)
    analysis = torch.einsum("odc,df->ofc", projection, t).flatten(1)
    channel_gram = analysis @ analysis.T
    groups = (
        compressor._weights_for(gh, gw, h > w)[2:]
        .detach()
        .double()
        .permute(3, 4, 0, 1, 2)
        .reshape(gh * gw, 2, 64, 64)
    )
    spatial = groups.new_zeros(gh * gw, 128, 128)
    spatial[:, :64, :64] = groups[:, 0]
    spatial[:, 64:, 64:] = groups[:, 1]
    gram = (spatial @ channel_gram @ spatial.mT).sum(0)
    f = grid.double().unflatten(-1, (4, 256))
    mean = f.mean(-2, keepdim=True)
    deviation = f - mean
    tiles = (
        deviation.reshape(b, ry, gh, rx, gw, 1024)
        .transpose(2, 3)
        .reshape(b, ry * rx, gh * gw, 1024)
    )
    observed = torch.einsum("sij,brsj->bri", spatial, tiles @ analysis.T)
    # With regional motion map L, the minimum-norm signal is L.T (L L.T)^+ observed.
    dual = (
        torch.linalg.pinv(gram, hermitian=True) @ observed.reshape(-1, 128).T
    ).T.reshape_as(observed)
    minimum = torch.einsum("sij,bri->brsj", spatial, dual) @ analysis
    delta = (
        minimum.reshape(b, ry, rx, gh, gw, 4, 256).transpose(2, 3).reshape_as(deviation)
    )
    flat = mean.expand_as(f).flatten(-2).float()
    matched = (mean + delta).flatten(-2).float()
    return flat, matched, float(delta.square().sum()), float(deviation.square().sum())


def main(args):
    torch.set_num_threads(4)
    raw = torch.load(args.base, mmap=True, map_location="cpu", weights_only=True)
    codec = (
        DetailVideoCodec(Config.from_checkpoint(raw["config"]))
        .eval()
        .requires_grad_(False)
    )
    codec.load_state_dict(
        {k[6:]: v for k, v in raw["model"].items() if k.startswith("video.")}
    )
    del raw
    checkpoint = torch.load(
        args.checkpoint, mmap=True, map_location="cpu", weights_only=True
    )
    if checkpoint.get("history_token") or checkpoint.get("frame_basis") is not None:
        raise ValueError(
            "this probe evaluates the learned regional token with its original codec"
        )
    state = checkpoint["model"]
    del checkpoint
    comp = RegionalFC2048().eval().requires_grad_(False)
    comp.load_state_dict(
        {
            k.removeprefix("compressor."): v
            for k, v in state.items()
            if k.startswith("compressor.")
        }
    )
    repair = OverlapRepair(256).eval().requires_grad_(False)
    if any(k.startswith("repair.grid_detail.") for k in state):
        repair.grid_detail = GridDetailDecoder().eval().requires_grad_(False)
    repair.load_state_dict(
        {
            k.removeprefix("repair."): v
            for k, v in state.items()
            if k.startswith("repair.")
        }
    )
    del state
    args.output.mkdir(parents=True, exist_ok=True)
    results = []
    for spec in json.loads(args.panels.read_text()):
        first = spec["first_frame"]
        if first % 4:
            raise ValueError("hand clip must start on a four-frame block boundary")
        warm = min(8, first)
        path = args.videos / spec["file"]
        raw = read_frames(path, first - warm, 72 + warm, native=True, max_edge=1024)
        rgb = torch.from_numpy(raw).permute(0, 3, 1, 2).float() / 255
        enc_state = None
        grids = []
        for block in rgb.split(4):
            g, enc_state = codec.encode_blocks(block[None], enc_state)
            grids.append(g[:, 0])
        source = []
        direct = []
        static = []
        proxy = []
        total = retained = 0.0
        code_norm = distance = 0.0
        motion_norm = motion_dist = 0.0
        largest = 0.0
        for i in range(warm // 4, len(grids)):
            target = grids[i]
            flat, matched, observed_energy, temporal_energy = projected_grid(
                comp, target
            )
            retained += observed_energy
            total += temporal_energy
            z = comp(target)
            alt = comp(matched)
            dz = (z - alt).unflatten(-1, (8, 256))
            largest = max(largest, float(dz.abs().max()))
            distance += float(dz.square().sum())
            code_norm += float(z.square().sum())
            motion_dist += float(dz[..., 128:].square().sum())
            motion_norm += float(z.unflatten(-1, (8, 256))[..., 128:].square().sum())
            tail = codec.decoder_state_from_tail(grids[i - 1]) if i else None
            source.append(rgb[4 * i : 4 * i + 4])
            for v, store in ((target, direct), (flat, static), (matched, proxy)):
                pixels = codec.decode_blocks(v[:, None], tail)[0][0]
                details = v.permute(0, 3, 1, 2).reshape(4, 256, *v.shape[1:3])
                store.append(repair(details, pixels))
        scores = score_hand(
            spec,
            path,
            first,
            [torch.cat(data) for data in (source, direct, proxy)],
            args.output / f"p{spec['pack']}-matched",
        )
        frozen = score_hand(
            spec,
            path,
            first,
            [torch.cat(data) for data in (source, direct, static)],
            args.output / f"p{spec['pack']}-mean",
        )
        row = dict(
            pack=spec["pack"],
            retained_latent_energy=retained / total if total else None,
            code_relative_l2=(distance / code_norm) ** 0.5 if code_norm else None,
            motion_code_relative_l2=(motion_dist / motion_norm) ** 0.5
            if motion_norm
            else None,
            code_max_difference=largest,
            static_native_db=frozen["compressed_native_db"],
            static_motion_amplitude=frozen["compressed_motion_amplitude"],
            **scores,
        )
        if largest > 1e-4:
            raise ValueError(
                f"projected grid changed the learned token by up to {largest:g}"
            )
        results.append(row)
        print(json.dumps(row), flush=True)
    (args.output / "metrics.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("videos", "base", "checkpoint", "panels", "output"):
        p.add_argument(arg, type=Path)
    with torch.no_grad():
        main(p.parse_args())
