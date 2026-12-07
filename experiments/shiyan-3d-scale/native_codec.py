"""Encode native 128³ geometry without discarding the finest input samples."""

import torch
from torch import nn
from torch.nn import functional as F

from shiyan.three_d.mesh_head import MeshDetail


def unpack_mesh_phases(phases, depth=4, side=4):
    batch, _, x, y, z = phases.shape
    return (
        phases.reshape(batch, side, side, depth, x, y, z)
        .permute(0, 4, 1, 5, 2, 6, 3)
        .reshape(batch, 1, side * x, side * y, depth * z)
    )


def pack_mesh_phases(grid, depth=4, side=4):
    batch, _, x, y, z = grid.shape
    return (
        grid.reshape(batch, x // side, side, y // side, side, z // depth, depth)
        .permute(0, 2, 4, 6, 1, 3, 5)
        .reshape(batch, side * side * depth, x // side, y // side, z // depth)
    )


class DecoderContext(nn.Module):
    """Refine coarse decoder features with spatial residual blocks."""

    def __init__(self, channels, depth, hidden_channels=64):
        super().__init__()
        self.input = nn.Conv3d(channels, hidden_channels, 1)
        self.blocks = nn.ModuleList(
            nn.Sequential(
                nn.Conv3d(hidden_channels, hidden_channels, 3, padding=1),
                nn.GELU(),
                nn.Conv3d(hidden_channels, hidden_channels, 3, padding=1),
            )
            for _ in range(depth)
        )
        self.output = nn.Conv3d(hidden_channels, channels, 1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, features):
        hidden = self.input(features)
        for block in self.blocks:
            hidden = hidden + block(hidden)
        return features + self.output(hidden)


class NativeShapeCodec(nn.Module):
    """Encode a 128³ lattice into a 32-channel latent for image conditioning."""

    def __init__(
        self,
        latent_side=8,
        decoder_context_depth=0,
        mesh_detail=False,
        mesh_detail_context=False,
        mesh_detail_coarse_depth=0,
        mesh_detail_fine_z=False,
        mesh_detail_local_depth=0,
        mesh_detail_fine_side=0,
        mesh_detail_fine_context=False,
        mesh_detail_fine_context_depth=0,
        mesh_compact_features=False,
    ):
        super().__init__()
        if latent_side not in (8, 16):
            raise ValueError("native shape latent must have side 8 or 16")
        if min(mesh_detail_coarse_depth, mesh_detail_local_depth) < 0:
            raise ValueError("mesh detail depths must be nonnegative")
        if mesh_detail_fine_side and (mesh_detail_fine_side <= 4 or mesh_detail_fine_z):
            raise ValueError("cubic fine detail requires a larger phase grid")
        if mesh_detail_fine_context and not mesh_detail_fine_side:
            raise ValueError("fine context needs the cubic mesh detail branch")
        if mesh_detail_fine_context_depth < 0 or (
            mesh_detail_fine_context_depth and not mesh_detail_fine_context
        ):
            raise ValueError("fine context depth requires the fine context branch")
        if (
            mesh_detail_context
            or mesh_detail_coarse_depth
            or mesh_detail_fine_z
            or mesh_detail_local_depth
            or mesh_detail_fine_side
            or mesh_compact_features
        ) and not mesh_detail:
            raise ValueError("mesh detail context requires a mesh detail decoder")
        self.latent_side = latent_side
        self.mesh_compact_features = mesh_compact_features
        self.encoder = nn.Sequential(
            nn.Conv3d(1, 12, 4, stride=2, padding=1),
            nn.GELU(),
            nn.Conv3d(12, 24, 4, stride=2, padding=1),
            nn.GELU(),
            nn.Conv3d(24, 32, 4, stride=2, padding=1),
            nn.GELU(),
            nn.Conv3d(32, 32, 4, stride=2, padding=1)
            if latent_side == 8
            else nn.Conv3d(32, 32, 3, padding=1),
        )
        first = (
            nn.ConvTranspose3d(32, 32, 4, stride=2, padding=1)
            if latent_side == 8
            else nn.Conv3d(32, 32, 3, padding=1)
        )
        self.decoder = nn.Sequential(
            first,
            nn.GELU(),
            nn.ConvTranspose3d(32, 24, 4, stride=2, padding=1),
            nn.GELU(),
            nn.ConvTranspose3d(24, 12, 4, stride=2, padding=1),
            nn.GELU(),
            nn.ConvTranspose3d(12, 1, 4, stride=2, padding=1),
        )
        self.context = None
        if decoder_context_depth:
            with torch.random.fork_rng(devices=[]):
                self.context = DecoderContext(32, decoder_context_depth)
        self.mesh_detail = None
        if mesh_detail:
            with torch.random.fork_rng(devices=[]):
                self.mesh_detail = nn.Sequential(
                    nn.Conv3d(12, 24, 3, padding=1),
                    nn.GELU(),
                    nn.Conv3d(24, 64, 1),
                )
            nn.init.zeros_(self.mesh_detail[-1].weight)
            nn.init.zeros_(self.mesh_detail[-1].bias)
        self.mesh_detail_local = None
        if mesh_detail_local_depth:
            with torch.random.fork_rng(devices=[]):
                self.mesh_detail_local = DecoderContext(
                    12, mesh_detail_local_depth, hidden_channels=16
                )
        self.mesh_detail_context = None
        if mesh_detail_context:
            with torch.random.fork_rng(devices=[]):
                self.mesh_detail_context = nn.Sequential(
                    nn.Conv3d(24, 24, 3, padding=1),
                    nn.GELU(),
                    nn.Conv3d(24, 24, 3, padding=1),
                    nn.GELU(),
                    nn.ConvTranspose3d(24, 64, 2, stride=2),
                )
            nn.init.zeros_(self.mesh_detail_context[-1].weight)
            nn.init.zeros_(self.mesh_detail_context[-1].bias)
        self.mesh_detail_coarse = None
        if mesh_detail_coarse_depth:
            with torch.random.fork_rng(devices=[]):
                self.mesh_detail_coarse = nn.Sequential(
                    DecoderContext(32, mesh_detail_coarse_depth),
                    nn.ConvTranspose3d(32, 32, 4, stride=2, padding=1),
                    nn.GELU(),
                    nn.ConvTranspose3d(32, 64, 2, stride=2),
                )
            nn.init.zeros_(self.mesh_detail_coarse[-1].weight)
            nn.init.zeros_(self.mesh_detail_coarse[-1].bias)
        self.mesh_detail_fine_z = None
        if mesh_detail_fine_z:
            with torch.random.fork_rng(devices=[]):
                self.mesh_detail_fine_z = nn.Sequential(
                    nn.Conv3d(12, 24, 3, padding=1),
                    nn.GELU(),
                    nn.Conv3d(24, 128, 1),
                )
            nn.init.zeros_(self.mesh_detail_fine_z[-1].weight)
            nn.init.zeros_(self.mesh_detail_fine_z[-1].bias)
        self.mesh_detail_fine_side = mesh_detail_fine_side
        self.mesh_detail_fine = None
        if mesh_detail_fine_side:
            with torch.random.fork_rng(devices=[]):
                self.mesh_detail_fine = nn.Sequential(
                    nn.Conv3d(12, 24, 3, padding=1),
                    nn.GELU(),
                    nn.Conv3d(24, mesh_detail_fine_side**3, 1),
                )
            nn.init.zeros_(self.mesh_detail_fine[-1].weight)
            nn.init.zeros_(self.mesh_detail_fine[-1].bias)
        self.mesh_detail_fine_context = None
        self.mesh_detail_fine_context_blocks = None
        if mesh_detail_fine_context:
            with torch.random.fork_rng(devices=[]):
                self.mesh_detail_fine_context = nn.ConvTranspose3d(
                    24, 24, 4, stride=2, padding=1, bias=False
                )
            nn.init.zeros_(self.mesh_detail_fine_context.weight)
        if mesh_detail_fine_context_depth:
            with torch.random.fork_rng(devices=[]):
                self.mesh_detail_fine_context_blocks = DecoderContext(
                    24, mesh_detail_fine_context_depth, hidden_channels=48
                )

    def encode(self, occupancy):
        return self.encoder(occupancy)

    def decode(self, code):
        if self.context is None:
            return self.decoder(code)
        features = self.decoder[1](self.decoder[0](code))
        return self.decoder[2:](self.context(features))

    def decode_with_mesh_detail(self, code):
        coarse = self.decoder[1](self.decoder[0](code))
        if self.context is not None:
            coarse = self.context(coarse)
        context = self.decoder[2:4](coarse)
        features = self.decoder[4:6](context)
        local = (
            features
            if self.mesh_detail_local is None
            else self.mesh_detail_local(features)
        )
        phases = self.mesh_detail(local)
        if self.mesh_detail_context is not None:
            phases = phases + self.mesh_detail_context(context)
        if self.mesh_detail_coarse is not None:
            phases = phases + self.mesh_detail_coarse(coarse)
        residual = unpack_mesh_phases(phases)
        if self.mesh_detail_fine_z is not None:
            fine = unpack_mesh_phases(self.mesh_detail_fine_z(features), depth=8)
            residual = fine + F.interpolate(
                residual, size=fine.shape[-3:], mode="trilinear", align_corners=True
            )
        if self.mesh_detail_fine is not None:
            hidden = self.mesh_detail_fine[0](local)
            if self.mesh_detail_fine_context is not None:
                fine_context = context
                if self.mesh_detail_fine_context_blocks is not None:
                    fine_context = self.mesh_detail_fine_context_blocks(fine_context)
                hidden = hidden + self.mesh_detail_fine_context(fine_context)
            fine = unpack_mesh_phases(
                self.mesh_detail_fine[2](self.mesh_detail_fine[1](hidden)),
                depth=self.mesh_detail_fine_side,
                side=self.mesh_detail_fine_side,
            )
            residual = fine + F.interpolate(
                residual, size=fine.shape[-3:], mode="trilinear", align_corners=True
            )
        detail = (
            MeshDetail(residual, context) if self.mesh_compact_features else residual
        )
        return self.decoder[6](features), detail


def decode_geometry(codec, code):
    if getattr(codec, "mesh_detail", None) is not None or getattr(
        codec, "compact_decoder_context", False
    ):
        return codec.decode_with_mesh_detail(code)
    return codec.decode(code), None
