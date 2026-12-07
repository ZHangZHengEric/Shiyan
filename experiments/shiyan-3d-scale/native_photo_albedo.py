"""Visible base-color residuals predicted from a frozen spatial RGB encoder."""

import torch
from torch import nn
from torch.nn import functional as F

from object_frame import frame_objects
from shape_codec import image_layers


def patch_input(pixels):
    srgb = (pixels + 1) * 0.5
    centers = F.interpolate(srgb, (16, 16), mode="bilinear", align_corners=False)
    mean = F.adaptive_avg_pool2d(srgb, (16, 16))
    return torch.cat((centers, mean), dim=1), centers


def normalize_features(features):
    channels = features.shape[1]
    return F.layer_norm(features.permute(0, 2, 3, 1), (channels,)).permute(0, 3, 1, 2)


def albedo_readout(channels, outputs=3):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(804)
        model = nn.Sequential(
            nn.Conv2d(channels, 48, 3, padding=1), nn.GELU(), nn.Conv2d(48, outputs, 1)
        )
        nn.init.zeros_(model[-1].weight)
        nn.init.zeros_(model[-1].bias)
    return model


def apply_radiometric_correction(srgb, parameters):
    linear = torch.where(
        srgb <= 0.04045,
        srgb / 12.92,
        ((srgb + 0.055).clamp_min(0) / 1.055).pow(2.4),
    )
    adjustment = (1.5 * parameters[:, :3].tanh()).exp()
    pedestal = 0.15 * parameters[:, 3:].tanh()
    corrected = linear * adjustment + pedestal

    # Express the change relative to the same linear-to-sRGB conversion so the
    # zero-initialized branch is exactly an identity through the full texture path.
    def as_srgb(value):
        return torch.where(
            value <= 0.0031308,
            12.92 * value,
            1.055 * value.clamp_min(0.0031308).pow(1 / 2.4) - 0.055,
        )

    return srgb + (as_srgb(corrected) - as_srgb(linear))


class NativePhotoAlbedo(nn.Module):
    def __init__(self, radiometric=False):
        super().__init__()
        self.encoder = nn.Sequential(*image_layers())
        self.radiometric = radiometric
        self.head = albedo_readout(102, outputs=4 if radiometric else 3)

    @classmethod
    def from_checkpoint(cls, path):
        state = torch.load(path, map_location="cpu", weights_only=True)
        model_format = state.get("format")
        if model_format not in (
            "native-photo-albedo-v1",
            "native-photo-albedo-radiometric-v1",
        ):
            raise ValueError("unsupported native photo albedo checkpoint")
        model = cls(radiometric=model_format == "native-photo-albedo-radiometric-v1")
        model.load_state_dict(state["model"])
        return model.eval().requires_grad_(False)

    def forward(self, images, present):
        framed, context = frame_objects(images, present, return_context=True)
        pixels = framed[present]
        rgb, _ = patch_input(pixels)
        encoded_pixels = pixels
        if pixels.shape[-2:] != (256, 256):
            encoded_pixels = F.interpolate(
                pixels, (256, 256), mode="bilinear", align_corners=False, antialias=True
            )
        features = normalize_features(self.encoder(encoded_pixels))
        parameters = self.head(torch.cat((rgb, features), dim=1))
        raw = (images[present] + 1) * 0.5
        identity = raw.new_zeros(len(raw), 2, 3)
        identity[:, 0, 0] = 1
        identity[:, 1, 1] = 1
        crop = context[:, 5] > 0.5
        inverse = identity.clone()
        height, width = raw.shape[-2:]
        ratios = raw.new_tensor((width, height)) / max(width, height)
        scale = context[:, 2:3].exp() / ratios
        inverse[crop, 0, 0] = 1 / scale[crop, 0]
        inverse[crop, 1, 1] = 1 / scale[crop, 1]
        inverse[crop, :, 2] = -context[crop, :2] / scale[crop]
        grid = F.affine_grid(inverse, raw.shape, align_corners=False)
        parameters = F.grid_sample(parameters, grid, align_corners=False)
        corrected = (
            apply_radiometric_correction(raw, parameters)
            if self.radiometric
            else raw + parameters
        )
        return corrected.clamp(0, 1)
