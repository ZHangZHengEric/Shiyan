"""Opt-in hand reconstruction diagnostic with an explicit 2048-element BF16 packet."""

import torch
from torch.nn import functional as F


REGION_SIZES = (4, 8, 16, 32, 64, 128)
PACKET_WIDTH = 2048


def interpolate_knots(knots):
    early, late = knots.unbind()
    return torch.stack((early / 2, early, (early + late) / 2, late))


def warp_previous_frame(previous_frame, displacement):
    _, _, height, width = previous_frame.shape
    y, x = torch.meshgrid(
        torch.arange(height, device=displacement.device),
        torch.arange(width, device=displacement.device),
        indexing="ij",
    )
    centers = torch.stack((x, y), -1).float() + 0.5
    grid = (centers + displacement.permute(0, 2, 3, 1)) * centers.new_tensor(
        (2 / width, 2 / height)
    ) - 1
    return F.grid_sample(
        previous_frame.expand(4, -1, -1, -1),
        grid,
        padding_mode="border",
        align_corners=False,
    )


def decode_motion(header, previous_frame, codec):
    _, _, height, width = previous_frame.shape
    fields = previous_frame.new_zeros((2, 2, height, width))
    for record in header[1:].reshape(-1, 7).tolist():
        level, y, x = map(int, record[:3])
        if not 0 <= level < len(REGION_SIZES):
            raise ValueError("invalid motion region size")
        side = REGION_SIZES[level]
        if not (0 <= y * side < height and 0 <= x * side < width):
            raise ValueError("motion region outside the image")
        fields[:, :, y * side : (y + 1) * side, x * side : (x + 1) * side] = (
            fields.new_tensor(record[3:]).reshape(2, 2, 1, 1)
        )
    pixels = warp_previous_frame(previous_frame, interpolate_knots(fields))
    return codec.encode_blocks(pixels[None])[0][:, 0]


class AdaptiveObservation:
    """The receiver has the packet, last reconstructed grid and a fixed residual basis."""

    def __init__(self, token, previous, codec, basis):
        if token.shape != (PACKET_WIDTH,) or token.dtype != torch.bfloat16:
            raise ValueError("expected one 2048-element BF16 packet")
        values = token.detach().float().cpu()
        regions = int(values[0])
        if not 0 <= regions <= 96:
            raise ValueError("invalid motion region count")
        end = 1 + 7 * regions
        previous_frame = codec.decode_blocks(previous[:, None].float())[0][:, -1]
        self.proxy = decode_motion(values[:end], previous_frame, codec)
        self.basis = basis
        count = int(values[end])
        offset = end + 1
        if not 0 <= count <= (len(values) - offset) // 7:
            raise ValueError("invalid residual record count")
        coords, ranks = [], []
        coefficients = torch.zeros(count, basis.shape[1])
        for i in range(count):
            y, x, rank = map(int, values[offset : offset + 3].tolist())
            offset += 3
            if not (
                0 <= y < self.proxy.shape[1]
                and 0 <= x < self.proxy.shape[2]
                and rank in (4, 12, 24)
                and offset + rank <= len(values)
            ):
                raise ValueError("invalid local residual record")
            coords.append((y, x))
            ranks.append(rank)
            coefficients[i, :rank] = values[offset : offset + rank]
            offset += rank
        self.y, self.x = (
            torch.tensor(coords, dtype=torch.long, device=basis.device).reshape(-1, 2).T
        )
        self.active = (
            torch.arange(basis.shape[1], device=basis.device)[None]
            < torch.tensor(ranks, device=basis.device)[:, None]
        )
        self.proxy[0, self.y, self.x] += coefficients.to(basis) @ basis.T

    def velocity(self, proposed, noise, gain):
        base = self.proxy - noise
        with torch.autocast("cuda", enabled=False):
            correction = ((proposed - base) * gain).float()
            local = correction[0, self.y, self.x]
            correction[0, self.y, self.x] = (
                local - ((local @ self.basis) * self.active) @ self.basis.T
            )
        return base + correction


class PacketBatch:
    """Each row has its own measured grid and projection onto unmeasured coefficients."""

    def __init__(self, rows):
        self.rows = rows
        self.proxy = torch.cat([row.proxy for row in rows])

    def velocity(self, proposed, noise, gain):
        return torch.cat(
            [
                observation.velocity(proposed[i : i + 1], noise[i : i + 1], gain)
                for i, observation in enumerate(self.rows)
            ]
        )
