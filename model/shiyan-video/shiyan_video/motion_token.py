"""A 2048-float reconstruction token combining local displacement and detail."""

import math

import torch
from torch.nn import functional as F
from .history_coefficients import ObservedGrid, _history_support, _transform


def _xy(h, w, device):
    y, x = torch.meshgrid(
        torch.arange(h, device=device), torch.arange(w, device=device), indexing="ij"
    )
    return torch.stack((x, y), -1).float()


class IntraPacket:
    """Four frames encoded without history, using a size-dependent set of low frequencies."""

    def __init__(self, codec, h, w):
        self.codec = codec
        device = codec.basis.device

        def cosine_basis(size):
            frequency = torch.arange(min(128, size), device=device)[:, None]
            position = torch.arange(size, device=device) + 0.5
            basis = (frequency * position * (math.pi / size)).cos() * math.sqrt(
                2 / size
            )
            basis[0] *= math.sqrt(0.5)
            return basis

        self.rows, self.columns = cosine_basis(h), cosine_basis(w)
        self.time = torch.tensor(
            [
                [0.5, 0.5, 0.5, 0.5],
                [0.5, 0.5, -0.5, -0.5],
                [2**-0.5, -(2**-0.5), 0, 0],
                [0, 0, 2**-0.5, -(2**-0.5)],
            ],
            device=device,
        )
        self.color = torch.tensor(
            [[1.0, 1.0, 1.0], [1.0, 0.0, -1.0], [1.0, -2.0, 1.0]], device=device
        )
        self.color = F.normalize(self.color, dim=1)
        ny, nx = len(self.rows), len(self.columns)
        fy = torch.arange(ny, device=device)[:, None] / h
        fx = torch.arange(nx, device=device) / w
        time_weight = self.time.new_tensor([1.0, 0.10, 0.04, 0.04])[:, None, None, None]
        color_weight = self.color.new_tensor([1.0, 0.25, 0.25])[None, :, None, None]
        priority = time_weight * color_weight / (fy.square() + fx.square() + 1e-7)
        self.indices = priority.flatten().argsort(descending=True, stable=True)[:2048]
        self.shape = (4, 3, ny, nx)

    def encode(self, frames):
        height, width = frames.shape[-2:]
        frames = F.pad(
            frames,
            (0, self.columns.shape[1] - width, 0, self.rows.shape[1] - height),
            mode="replicate",
        )
        bands = torch.einsum(
            "ij,cl,jlhw->ichw", self.time, self.color, frames.float() - 0.5
        )
        coeff = self.rows @ bands @ self.columns.T
        selected = coeff.flatten()[self.indices]
        return F.pad(selected, (0, 2048 - len(selected)))

    def decode(self, token):
        coeff = token.new_zeros(self.shape, dtype=torch.float32)
        coeff.flatten()[self.indices] = token[: len(self.indices)].float()
        bands = self.rows.T @ coeff @ self.columns
        pixels = torch.einsum("ij,cl,ichw->jlhw", self.time, self.color, bands) + 0.5
        return self.codec.encode_blocks(pixels[None])[0][:, 0]


class MotionPacket:
    """Derive all addresses from history. Only encode() sees the current block."""

    def __init__(self, previous, older, codec, *, first_keyframe=False):
        self.codec = codec
        self.previous = previous.float()
        frames = codec.decode_blocks(self.previous[:, None])[0].float()
        self.last = frames[:, -1:]
        self.b, _, _, self.h, self.w = frames.shape
        self.intra = IntraPacket(codec, self.h, self.w) if first_keyframe else None
        self.cy = max(1, round(self.h / 28))
        self.cx = max(1, round(self.w / 28))
        scores = (frames - frames[:, :1]).abs().mean((1, 2))[:, None]
        activity = F.adaptive_avg_pool2d(scores, (self.cy, self.cx)).flatten(1)
        count = min(96, self.cy * self.cx)
        self.cells = (
            activity.argsort(dim=-1, descending=True, stable=True)[:, :count]
            .sort(dim=-1)
            .values
        )
        self.n_flow = 4 * count
        self.support = _history_support(
            self.previous, older.float(), limit=2048 - self.n_flow
        )
        self.ph = max(4, round(self.h / self.cy))
        self.pw = max(4, round(self.w / self.cx))

    def _flow(self, values):
        # Positions at frames 2 and 4; interpolate the other two from the prior endpoint.
        early, late = values.reshape(self.b, -1, 2, 2).unbind(2)
        vectors = torch.stack(
            (early * 0.5, early, (early + late) * 0.5, late), 1
        ).transpose(2, 3)
        dense = values.new_zeros(self.b, 4, 2, self.cy * self.cx)
        dense.scatter_(3, self.cells[:, None, None].expand_as(vectors), vectors)
        return dense.reshape(self.b * 4, 2, self.cy, self.cx)

    def _anchor(self, values):
        motion = F.interpolate(
            self._flow(values.float()),
            (self.h, self.w),
            mode="bilinear",
            align_corners=False,
        )
        xy = _xy(self.h, self.w, values.device)
        xy = (xy + 0.5 + motion.permute(0, 2, 3, 1)) * xy.new_tensor(
            (2 / self.w, 2 / self.h)
        ) - 1
        frames = self.last.expand(-1, 4, -1, -1, -1).flatten(0, 1)
        shifted = F.grid_sample(frames, xy, padding_mode="border", align_corners=False)
        return self.codec.encode_blocks(shifted.reshape(self.b, 4, 3, self.h, self.w))[
            0
        ][:, 0]

    def _match(self, current_frames):
        h, w = self.h, self.w
        device = self.cells.device
        centers = torch.stack(
            (
                (self.cells % self.cx + 0.5) * w / self.cx - 0.5,
                (self.cells // self.cx + 0.5) * h / self.cy - 0.5,
            ),
            -1,
        )
        y, x = torch.meshgrid(
            torch.linspace(-0.52, 0.52, 9, device=device) * self.ph,
            torch.linspace(-0.52, 0.52, 9, device=device) * self.pw,
            indexing="ij",
        )
        sample = centers[:, :, None] + torch.stack((x, y), -1).reshape(1, 1, 81, 2)
        displacement = centers.new_zeros(self.b, 2, self.cells.shape[1], 2)
        shifts = _xy(5, 5, device).reshape(25, 2) - 2
        source = self.last.expand(-1, 2, -1, -1, -1).flatten(0, 1)
        target = current_frames[:, [1, 3]].flatten(0, 1).float()
        target = F.pad(
            target, (0, w - target.shape[-1], 0, h - target.shape[-2]), mode="replicate"
        )

        def patches(image, coords):
            norm = (coords + 0.5) * coords.new_tensor((2 / w, 2 / h)) - 1
            values = F.grid_sample(
                image,
                norm.reshape(self.b * 2, -1, 81, 2),
                padding_mode="border",
                align_corners=False,
            )
            return values.reshape(self.b, 2, 3, *coords.shape[2:-1])

        for scale, step in ((0.125, 12.0), (0.25, 4.0), (0.5, 1.5), (1.0, 0.5)):
            a = F.interpolate(source, scale_factor=scale, mode="area")
            b = F.interpolate(target, scale_factor=scale, mode="area")
            truth = patches(b, sample[:, None].expand(-1, 2, -1, -1, -1)).unsqueeze(3)
            proposed = displacement[:, :, None] + step * shifts[None, None, :, None]
            coords = sample[:, None, None] + proposed[:, :, :, :, None]
            errors = (patches(a, coords) - truth).abs().mean(
                (2, 5)
            ) + 0.0001 * proposed.abs().sum(-1)
            choice = errors.argmin(dim=2)
            displacement = proposed.gather(
                2, choice[:, :, None, :, None].expand(-1, -1, 1, -1, 2)
            ).squeeze(2)
        return displacement.transpose(1, 2).reshape(self.b, -1)

    def encode(self, current_grid, current_frames):
        values = self._match(current_frames)
        residual = _transform(current_grid.float() - self._anchor(values)).flatten(1)
        token = torch.cat((values, residual.gather(1, self.support)), 1)
        token = F.pad(token, (0, 2048 - token.shape[1]))
        if self.intra is not None:
            token[0] = self.intra.encode(current_frames[0])
        return token

    def decode(self, token):
        if token.shape != (self.b, 2048):
            raise ValueError("expected one 2048-float motion token per block")
        values = token[:, : self.n_flow]
        if self.intra is not None:
            values = values.clone()
            values[0].zero_()
        anchor = self._anchor(values)
        residual = torch.zeros_like(anchor).reshape(self.b, -1)
        residual.scatter_(
            1, self.support, token[:, self.n_flow : self.n_flow + self.support.shape[1]]
        )
        output = anchor + _transform(residual.reshape_as(anchor), inverse=True)
        if self.intra is not None:
            output[:1] = self.intra.decode(token[0])
        return output


class MotionObservation(ObservedGrid):
    def __init__(self, token, layout):
        self.proxy = layout.decode(token)
        self.support = layout.support
        self.intra = layout.intra

    def velocity(self, proposed, initial_noise, gain):
        velocity = super().velocity(proposed, initial_noise, gain)
        if self.intra is not None:
            base = self.proxy[:1] - initial_noise[:1]
            change = (proposed[:1] - base) * gain
            with torch.autocast("cuda", enabled=False):
                # Remove observed low-frequency corrections. The spatial codec projects
                # these pixels back into its representable subspace.
                pixels = self.intra.codec.decode_blocks(change.float()[:, None])[0][0]
                low = self.intra.decode(self.intra.encode(pixels))
            velocity = torch.cat((base + change - low, velocity[1:]))
        return velocity
