"""Frozen DINOv2 patch features for image-to-shape conditioning."""

import torch
from torch import nn
from torch.nn import functional as F


@torch.no_grad()
def dino_patch_features(model, photos):
    photos = F.interpolate(photos, (224, 224), mode="bilinear", align_corners=False)
    mean = photos.new_tensor((0.485, 0.456, 0.406))[None, :, None, None]
    deviation = photos.new_tensor((0.229, 0.224, 0.225))[None, :, None, None]
    pixels = (photos.mul(0.5).add(0.5) - mean) / deviation
    tokens = model(pixel_values=pixels).last_hidden_state[:, 1:]
    channels = model.config.hidden_size
    if tokens.shape[1:] != (256, channels):
        raise ValueError("expected sixteen-by-sixteen DINOv2 patch features")
    return tokens.transpose(1, 2).reshape(len(photos), channels, 16, 16)


class PretrainedRGBFeatures(nn.Module):
    def __init__(self, config):
        super().__init__()
        from transformers import Dinov2Config, Dinov2Model

        settings = Dinov2Config.from_dict(config)
        if settings.hidden_size != 384 or settings.patch_size != 14:
            raise ValueError("use the DINOv2 ViT-S/14 backbone")
        self.backbone = Dinov2Model(settings).eval().requires_grad_(False)
        self.projection = nn.Conv2d(settings.hidden_size, 96, 1, bias=False)
        nn.init.zeros_(self.projection.weight)

    def train(self, mode=True):
        super().train(mode)
        self.backbone.eval()
        return self

    def forward(self, pixels, spatial_size):
        features = dino_patch_features(self.backbone, pixels)
        normalized = F.layer_norm(features.permute(0, 2, 3, 1), (features.shape[1],))
        projected = self.projection(normalized.permute(0, 3, 1, 2))
        if projected.shape[-2:] != spatial_size:
            projected = F.interpolate(
                projected, size=spatial_size, mode="bilinear", align_corners=False
            )
        return projected
