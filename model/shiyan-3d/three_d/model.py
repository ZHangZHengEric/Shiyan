"""Randomly initialized image/text-conditioned triplane and surface fields."""

from dataclasses import dataclass, replace
from math import gcd

import torch
from torch import nn
from torch.nn import functional as F

from .camera import PixelConditionedField, image_viewport, sample_pixels


@dataclass(frozen=True)
class ModelConfig:
    image_size: int = 256
    patch_size: int = 8
    text_bytes: int = 128
    width: int = 512
    heads: int = 8
    image_layers: int = 4
    text_layers: int = 3
    fusion_layers: int = 12
    plane_tokens: int = 8
    plane_size: int = 64
    plane_channels: int = 48
    plane_upsampling: str = "learned"
    architecture: str = "separate"
    condition_reads: int = 1
    view_shape_points: int = 0
    shape_lift_resolution: int = 0
    local_image_channels: int = 0
    depth_conditioning: bool = False
    material_residual_side: int = 0
    material_photo_read: bool = False
    material_rgb_residual_width: int = 0
    material_query_photo_width: int = 0
    material_query_patch_albedo: bool = False
    material_query_patch_side: int = 8

    def __post_init__(self):
        if any(
            type(value) is not int or value < 1
            for name, value in vars(self).items()
            if name
            not in (
                "plane_upsampling",
                "architecture",
                "view_shape_points",
                "shape_lift_resolution",
                "local_image_channels",
                "depth_conditioning",
                "material_residual_side",
                "material_photo_read",
                "material_rgb_residual_width",
                "material_query_photo_width",
                "material_query_patch_albedo",
            )
        ):
            raise ValueError(
                "Model dimensions and layer counts must be positive integers"
            )
        if type(self.view_shape_points) is not int or self.view_shape_points < 0:
            raise ValueError("view_shape_points must be a nonnegative integer")
        if type(self.local_image_channels) is not int or self.local_image_channels < 0:
            raise ValueError("local_image_channels must be a nonnegative integer")
        if (
            type(self.material_rgb_residual_width) is not int
            or self.material_rgb_residual_width < 0
        ):
            raise ValueError(
                "material RGB residual width must be a nonnegative integer"
            )
        if (
            type(self.material_query_photo_width) is not int
            or self.material_query_photo_width < 0
            or (
                self.material_query_photo_width
                and not (self.local_image_channels and self.material_rgb_residual_width)
            )
        ):
            raise ValueError(
                "material photo queries require local image features and an RGB residual"
            )
        if self.material_query_patch_side not in (8, 16) or (
            self.material_query_patch_side != 8 and not self.material_query_photo_width
        ):
            raise ValueError(
                "material photo queries support an 8×8 or 16×16 patch grid"
            )
        if type(self.material_query_patch_albedo) is not bool or (
            self.material_query_patch_albedo and not self.material_query_photo_width
        ):
            raise ValueError("patch albedo requires material photo queries")
        if (
            type(self.material_residual_side) is not int
            or not 0 <= self.material_residual_side <= self.plane_size
        ):
            raise ValueError(
                "material residual side must be between zero and the plane size"
            )
        if type(self.depth_conditioning) is not bool or (
            self.depth_conditioning and not self.local_image_channels
        ):
            raise ValueError("depth conditioning requires local image features")
        if type(self.material_photo_read) is not bool or (
            self.material_photo_read
            and not (self.local_image_channels and self.material_residual_side)
        ):
            raise ValueError(
                "material photo reads require local image features and a residual plane"
            )
        if self.local_image_channels and (
            self.shape_lift_resolution or self.image_size % 4
        ):
            raise ValueError(
                "local image features require divisible-by-four images and a triplane field"
            )
        if (
            type(self.shape_lift_resolution) is not int
            or self.shape_lift_resolution < 0
            or self.shape_lift_resolution == 1
            or (
                self.shape_lift_resolution
                and self.view_shape_points != self.shape_lift_resolution**3
            )
        ):
            raise ValueError("shape lift requires one view shape point per grid cell")
        if self.image_size % self.patch_size or self.width % self.heads:
            raise ValueError("image_size must divide into patches and width into heads")
        if self.text_bytes < 2:
            raise ValueError(
                "text_bytes must reserve space for the start token and caption"
            )
        if self.plane_upsampling not in ("learned", "bilinear", "resize_conv"):
            raise ValueError(
                "plane_upsampling must be learned, bilinear or resize_conv"
            )
        if self.architecture not in ("separate", "shared"):
            raise ValueError("architecture must be separate or shared")
        if self.condition_reads > 1 and (
            self.architecture != "shared" or self.fusion_layers % self.condition_reads
        ):
            raise ValueError(
                "multiple condition reads must evenly divide shared fusion layers"
            )
        if self.plane_upsampling == "learned":
            scale, remainder = divmod(self.plane_size, 2 * self.plane_tokens)
            if remainder or scale.bit_count() != 1:
                raise ValueError(
                    "learned plane_size must equal 2 * plane_tokens times a power of two"
                )
        if self.plane_upsampling == "resize_conv":
            scale, remainder = divmod(self.plane_size, self.plane_tokens)
            if remainder or scale.bit_count() != 1:
                raise ValueError(
                    "resize_conv plane_size must equal plane_tokens times a power of two"
                )


MATERIAL_CHANNELS = (
    "red",
    "green",
    "blue",
    "roughness",
    "metallic",
    "alpha",
    "transmission",
)


@dataclass(frozen=True)
class ImageConditionedField:
    planes: torch.Tensor
    coarse_sdf: torch.Tensor
    has_images: torch.Tensor

    @property
    def device(self):
        return self.planes.device


class MaterialPhotoRead(nn.Module):
    def __init__(self, config):
        super().__init__()
        channels = config.plane_channels
        self.side = config.material_residual_side
        self.patch_size = config.patch_size
        self.has_view_token = bool(config.view_shape_points)
        self.color_token = nn.Linear(3, channels, bias=False)
        self.memory_projection = nn.Linear(config.width, channels)
        self.query_norm = nn.LayerNorm(channels)
        self.read = nn.MultiheadAttention(
            channels, gcd(channels, config.heads), batch_first=True
        )

    def forward(self, planes, images, memory, padding):
        batch, count, channels = planes.shape[:3]
        rgb = F.avg_pool2d(images.flatten(0, 1), self.patch_size)
        rgb = rgb.flatten(2).transpose(1, 2)
        if self.has_view_token:
            rgb = F.pad(rgb, (0, 0, 1, 0))
        rgb = self.color_token(rgb.reshape(batch, -1, 3))
        memory = self.memory_projection(memory) + F.pad(
            rgb, (0, 0, 0, memory.shape[1] - rgb.shape[1])
        )
        pool = F.adaptive_avg_pool2d(planes.flatten(0, 1), self.side)
        queries = pool.reshape(batch, count, channels, -1).transpose(2, 3).flatten(1, 2)
        correction, _ = self.read(
            self.query_norm(queries),
            memory,
            memory,
            key_padding_mask=padding,
            need_weights=False,
        )
        return correction.reshape(batch, count, self.side, self.side, channels).permute(
            0, 1, 4, 2, 3
        )


class MaterialColorQuery(nn.Module):
    """Read local photo colors directly for each queried surface position."""

    def __init__(
        self, field_channels, image_channels, width, *, patch_albedo=False, patch_side=8
    ):
        super().__init__()
        self.patch_side = patch_side
        token_channels = image_channels + 3 + 2 + 8
        self.query = nn.Linear(field_channels + 6, width)
        self.key = nn.Linear(token_channels, width)
        self.value = nn.Linear(token_channels, width)
        self.output = nn.Linear(width, 3, bias=False)
        nn.init.zeros_(self.output.weight)
        self.patch_albedo = nn.Linear(token_channels, 3) if patch_albedo else None
        self.albedo_mix = nn.Linear(width, 1) if patch_albedo else None
        if self.albedo_mix is not None:
            nn.init.zeros_(self.albedo_mix.weight)
            nn.init.zeros_(self.albedo_mix.bias)

    def prepare(self, images, pixel_maps, cameras, present):
        batch, views = images.shape[:2]
        if not views:
            key = pixel_maps.new_zeros((batch, 1, self.key.out_features))
            value = F.pad(key, (0, 4)) if self.patch_albedo is not None else key
            return key, value, present.new_ones((batch, 1))
        side = self.patch_side
        size = side * side
        coords = torch.linspace(
            -1, 1, side, dtype=pixel_maps.dtype, device=images.device
        )
        vertical, horizontal = torch.meshgrid(coords, coords, indexing="ij")
        locations = torch.stack((horizontal, vertical), dim=-1).reshape(1, 1, size, 2)
        raw = F.adaptive_avg_pool2d(images.flatten(0, 1), side)
        visual = F.adaptive_avg_pool2d(pixel_maps, side)
        patches = torch.cat((raw.to(visual.dtype), visual), dim=1)
        patches = patches.flatten(2).transpose(1, 2).reshape(batch, views, size, -1)
        tokens = torch.cat(
            (
                patches,
                locations.expand(batch, views, -1, -1),
                cameras[:, :, None].expand(-1, -1, size, -1),
            ),
            dim=-1,
        ).flatten(1, 2)
        # A zero token also handles text-only input and permits a query to abstain.
        key = F.pad(self.key(tokens), (0, 0, 1, 0))
        value = self.value(tokens)
        if self.patch_albedo is not None:
            albedo = self.patch_albedo(tokens).sigmoid()
            value = torch.cat((value, albedo, torch.ones_like(albedo[..., :1])), dim=-1)
        value = F.pad(value, (0, 0, 1, 0))
        allowed = F.pad(present.repeat_interleave(size, dim=1), (1, 0), value=True)
        return key, value, allowed

    def forward(self, features, points, color, memory):
        key, value, allowed = memory
        query = self.query(torch.cat((features, points, color), dim=-1))
        read = F.scaled_dot_product_attention(
            query[:, None],
            key[:, None],
            value[:, None],
            attn_mask=allowed[:, None, None],
        )
        read = read[:, 0]
        if self.albedo_mix is None:
            return self.output(read)
        learned, observed, support = read.split((self.value.out_features, 3, 1), dim=-1)
        srgb = (observed.float() / support.float().clamp_min(1e-6)).clamp(0, 1)
        linear = torch.where(
            srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055).pow(2.4)
        )
        observed_logits = torch.logit(linear, eps=1e-4).to(color.dtype)
        mix = support * self.albedo_mix(query).tanh()
        return self.output(learned) + mix * (observed_logits - color)


def device_for(name: str) -> torch.device:
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(name)


def text_tokens(text: str, limit: int) -> torch.Tensor:
    # Zero is padding, one is a start token, and the 256 possible bytes start at two.
    text = text.strip()
    encoded = (
        text.encode("utf-8")[: limit - 1]
        .decode("utf-8", errors="ignore")
        .encode("utf-8")
    )
    return torch.tensor(
        [1, *(byte + 2 for byte in encoded), *([0] * (limit - 1 - len(encoded)))]
    )


def encoder(config: ModelConfig, layers: int) -> nn.TransformerEncoder:
    layer = nn.TransformerEncoderLayer(
        config.width,
        config.heads,
        config.width * 4,
        activation="gelu",
        dropout=0,
        batch_first=True,
        norm_first=True,
    )
    return nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)


class Shiyan3D(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        patches = (config.image_size // config.patch_size) ** 2
        self.patch_embed = nn.Conv2d(
            3, config.width, config.patch_size, stride=config.patch_size
        )
        self.image_positions = nn.Parameter(torch.randn(patches, config.width) * 0.02)
        if config.local_image_channels:
            channels = config.local_image_channels
            self.pixel_encoder = nn.Sequential(
                nn.Conv2d(3, channels, 5, stride=2, padding=2),
                nn.GELU(),
                nn.Conv2d(channels, channels, 3, stride=2, padding=1),
                nn.GELU(),
            )
            self.camera_head = nn.Sequential(
                nn.LayerNorm(config.width),
                nn.Linear(config.width, config.width),
                nn.GELU(),
                nn.Linear(config.width, 8),
            )
        if config.depth_conditioning:
            self.depth_decoder = nn.Sequential(
                nn.Conv2d(config.width, 32, 1),
                nn.GELU(),
                nn.Upsample(
                    size=config.image_size // 4, mode="bilinear", align_corners=False
                ),
                nn.Conv2d(32, 2, 3, padding=1),
            )
        if config.view_shape_points:
            self.view_shape_query = nn.Parameter(torch.randn(1, 1, config.width) * 0.02)
            self.view_shape_head = nn.Linear(config.width, config.view_shape_points)
        if config.architecture == "shared":
            self.input_encoder = encoder(config, config.image_layers)
        else:
            self.image_encoder = encoder(config, config.image_layers)
            self.text_encoder = encoder(config, config.text_layers)
        self.byte_embed = nn.Embedding(258, config.width, padding_idx=0)
        self.text_positions = nn.Parameter(
            torch.randn(config.text_bytes, config.width) * 0.02
        )
        self.image_type = nn.Parameter(torch.randn(config.width) * 0.02)
        self.text_type = nn.Parameter(torch.randn(config.width) * 0.02)
        self.plane_queries = nn.Parameter(
            torch.randn(3 * config.plane_tokens**2, config.width) * 0.02
        )
        if config.architecture == "shared":
            self.read_inputs = nn.MultiheadAttention(
                config.width, config.heads, batch_first=True
            )
            self.input_norm = nn.LayerNorm(config.width)
            self.fusion = encoder(config, config.fusion_layers)
            self.plane_norm = nn.LayerNorm(config.width)
            if config.condition_reads > 1:
                self.query_norm = nn.LayerNorm(config.width)
        else:
            layer = nn.TransformerDecoderLayer(
                config.width,
                config.heads,
                config.width * 4,
                activation="gelu",
                dropout=0,
                batch_first=True,
                norm_first=True,
            )
            self.fusion = nn.TransformerDecoder(
                layer, config.fusion_layers, norm=nn.LayerNorm(config.width)
            )
        resize_conv = config.plane_upsampling == "resize_conv"
        projected_channels = config.plane_channels * (1 if resize_conv else 4)
        self.plane_projection = nn.Linear(config.width, projected_channels)
        self.plane_refinement = nn.Sequential(
            nn.Identity() if resize_conv else nn.PixelShuffle(2),
            nn.Conv2d(config.plane_channels, config.plane_channels, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(config.plane_channels, config.plane_channels, 3, padding=1),
        )
        if resize_conv:
            scale = config.plane_size // config.plane_tokens
            channels = config.plane_channels
            stages = []
            for _ in range(scale.bit_length() - 1):
                stages.extend(
                    (
                        nn.Upsample(
                            scale_factor=2, mode="bilinear", align_corners=False
                        ),
                        nn.Conv2d(
                            channels, channels, 3, padding=1, padding_mode="replicate"
                        ),
                        nn.GELU(),
                    )
                )
            self.plane_upsampler = nn.Sequential(*stages)
        elif config.plane_upsampling == "learned":
            scale = config.plane_size // (2 * config.plane_tokens)
            channels = config.plane_channels
            self.plane_upsampler = nn.Sequential(
                *(
                    nn.Sequential(
                        nn.Conv2d(channels, channels * 4, 3, padding=1),
                        nn.PixelShuffle(2),
                        nn.GELU(),
                    )
                    for _ in range(scale.bit_length() - 1)
                )
            )
        else:
            self.plane_upsampler = nn.Upsample(
                size=(config.plane_size, config.plane_size),
                mode="bilinear",
                align_corners=True,
            )
        field_width = max(32, config.width // 2)
        field_input = 3 * config.plane_channels + 3
        if config.local_image_channels:
            field_input += config.local_image_channels + 1
        if config.depth_conditioning:
            field_input += 3
        if config.architecture == "shared":
            self.field = nn.Sequential(
                nn.Linear(field_input, field_width),
                nn.Softplus(beta=20),
                nn.Linear(field_width, field_width),
                nn.Softplus(beta=20),
            )
            self.sdf_head = nn.Linear(field_width, 1)
            self.material_head = nn.Linear(field_width, len(MATERIAL_CHANNELS))
        else:
            self.sdf_head = nn.Sequential(
                nn.Linear(field_input, field_width),
                nn.Softplus(beta=20),
                nn.Linear(field_width, field_width),
                nn.Softplus(beta=20),
                nn.Linear(field_width, 1),
            )
            self.material_head = nn.Sequential(
                nn.Linear(field_input, field_width),
                nn.GELU(),
                nn.Linear(field_width, field_width),
                nn.GELU(),
                nn.Linear(field_width, len(MATERIAL_CHANNELS)),
            )
        self.material_plane_residual = None
        self.material_rgb_residual = None
        self.material_photo_reader = (
            MaterialPhotoRead(config) if config.material_photo_read else None
        )
        if config.material_residual_side:
            channels = config.plane_channels
            self.material_plane_residual = nn.Sequential(
                nn.Conv2d(channels, channels, 3, padding=1),
                nn.GELU(),
                nn.Conv2d(channels, channels, 3, padding=1),
            )
            nn.init.zeros_(self.material_plane_residual[-1].weight)
            nn.init.zeros_(self.material_plane_residual[-1].bias)
        if config.material_rgb_residual_width:
            channels = config.material_rgb_residual_width
            features = field_width if config.architecture == "shared" else field_input
            self.material_rgb_residual = nn.Sequential(
                nn.Linear(features + 3, channels),
                nn.GELU(),
                nn.Linear(channels, channels),
                nn.GELU(),
                nn.Linear(channels, 3),
            )
        # PyTorch's Transformer containers clone their layers. Initialize each clone independently.
        self.apply(self._initialize)
        if self.material_rgb_residual is not None:
            nn.init.zeros_(self.material_rgb_residual[-1].weight)
            nn.init.zeros_(self.material_rgb_residual[-1].bias)
        if self.material_photo_reader is not None:
            nn.init.zeros_(self.material_photo_reader.read.out_proj.weight)
            nn.init.zeros_(self.material_photo_reader.read.out_proj.bias)
        if config.local_image_channels:
            with torch.no_grad():
                self.camera_head[-1].bias[0] = 1
        self.material_color_query = None
        if config.material_query_photo_width:
            features = field_width if config.architecture == "shared" else field_input
            self.material_color_query = MaterialColorQuery(
                features,
                config.local_image_channels,
                config.material_query_photo_width,
                patch_albedo=config.material_query_patch_albedo,
                patch_side=config.material_query_patch_side,
            )
        if config.shape_lift_resolution:
            self.reset_sdf_residual()

    def reset_sdf_residual(self):
        head = (
            self.sdf_head if isinstance(self.sdf_head, nn.Linear) else self.sdf_head[-1]
        )
        nn.init.zeros_(head.weight)
        nn.init.zeros_(head.bias)

    @staticmethod
    def _initialize(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        if isinstance(module, nn.MultiheadAttention):
            nn.init.xavier_uniform_(module.in_proj_weight)
            nn.init.zeros_(module.in_proj_bias)

    def encode(
        self,
        images: torch.Tensor,
        image_present: torch.Tensor,
        tokens: torch.Tensor,
        text_present: torch.Tensor,
        *,
        return_view_shape: bool = False,
        observed_cameras: torch.Tensor | None = None,
        camera_teacher_ratio: float = 0.0,
    ):
        shared = self.config.architecture == "shared"
        image_encoder = self.input_encoder if shared else self.image_encoder
        text_encoder = self.input_encoder if shared else self.text_encoder
        batch, views = images.shape[:2]
        # Omit padded views from the image encoder, especially for text-only examples.
        use_view_shape = self.config.view_shape_points > 0
        if return_view_shape and not use_view_shape:
            raise ValueError("view shape supervision requires view_shape_points")
        patches = self.image_positions.shape[0] + int(use_view_shape)
        view_mask = image_present.reshape(-1)
        vision = self.image_positions.new_zeros(
            batch * views, patches, self.config.width
        )
        if self.config.local_image_channels:
            side = self.config.image_size // 4
            pixel_maps = vision.new_zeros(
                batch * views, self.config.local_image_channels, side, side
            )
        depth_maps = (
            vision.new_zeros(batch * views, 2, side, side)
            if self.config.depth_conditioning
            else None
        )
        depth_viewport = (
            vision.new_zeros(batch * views, 1, side, side)
            if self.config.depth_conditioning
            else None
        )
        if view_mask.any():
            pixels = images.flatten(0, 1)[view_mask]
            features = self.patch_embed(pixels).flatten(2).transpose(1, 2)
            features = features + self.image_positions
            if use_view_shape:
                features = torch.cat(
                    (self.view_shape_query.expand(len(features), -1, -1), features),
                    dim=1,
                )
            encoded = image_encoder(features) + self.image_type
            vision[view_mask] = encoded.to(vision.dtype)
            if self.config.local_image_channels:
                pixel_maps[view_mask] = self.pixel_encoder(pixels).to(pixel_maps.dtype)
            if depth_maps is not None:
                patch_side = self.config.image_size // self.config.patch_size
                spatial = (
                    encoded[:, int(use_view_shape) :]
                    .transpose(1, 2)
                    .reshape(len(encoded), self.config.width, patch_side, patch_side)
                )
                depth, foreground = self.depth_decoder(spatial).unbind(1)
                depth_maps[view_mask] = torch.stack(
                    (2.7 + 1.5 * depth.tanh(), foreground), dim=1
                ).to(depth_maps.dtype)
                depth_viewport[view_mask] = image_viewport(pixels).to(depth_maps.dtype)
        if self.config.local_image_channels:
            predicted_cameras = self.camera_head(vision.mean(dim=1)).reshape(
                batch, views, 8
            )
            cameras = predicted_cameras
            if observed_cameras is not None and camera_teacher_ratio > 0:
                teacher = (
                    torch.rand((batch, views, 1), device=vision.device)
                    < camera_teacher_ratio
                )
                cameras = torch.where(teacher, observed_cameras, predicted_cameras)
        if return_view_shape or self.config.shape_lift_resolution:
            view_tokens = vision[:, 0].reshape(batch, views, self.config.width)
            view_shape = self.view_shape_head(view_tokens)
        vision = vision.reshape(batch, views * patches, self.config.width)
        vision_padding = ~image_present.repeat_interleave(patches, dim=1)

        token_padding = tokens.eq(0)
        language = self.text_positions.new_zeros(
            batch, tokens.shape[1], self.config.width
        )
        if text_present.any():
            embedded = self.byte_embed(tokens[text_present]) + self.text_positions
            encoded = text_encoder(
                embedded, src_key_padding_mask=token_padding[text_present]
            )
            language[text_present] = (encoded + self.text_type).to(language.dtype)
        language_padding = token_padding | ~text_present[:, None]
        memory = torch.cat((vision, language), dim=1)
        padding = torch.cat((vision_padding, language_padding), dim=1)
        planes = self.decode_tokens(memory, padding)
        if self.config.local_image_channels:
            material_photo_adjustment = (
                self.material_photo_reader(planes, images, memory, padding)
                if self.material_photo_reader is not None
                else None
            )
            material_color_memory = (
                self.material_color_query.prepare(
                    images, pixel_maps, cameras, image_present
                )
                if self.material_color_query is not None
                else None
            )
            planes = PixelConditionedField(
                planes,
                pixel_maps.reshape(batch, views, *pixel_maps.shape[1:]),
                cameras,
                image_present,
                predicted_cameras,
                depth_maps.reshape(batch, views, 2, side, side)
                if depth_maps is not None
                else None,
                depth_viewport.reshape(batch, views, 1, side, side)
                if depth_viewport is not None
                else None,
                material_photo_adjustment,
                material_color_memory,
            )
        if self.config.shape_lift_resolution:
            planes = self.lift_view_shapes(planes, view_shape, image_present)
        return (planes, view_shape) if return_view_shape else planes

    def lift_view_shapes(self, planes, view_shape, image_present):
        present = image_present[:, :, None]
        logits = (view_shape * present).sum(dim=1) / present.sum(dim=1).clamp(min=1)
        support = (-0.02 * logits).clamp(-0.12, 0.12)
        size = self.config.shape_lift_resolution
        coarse_sdf = support.reshape(-1, 1, size, size, size)
        return ImageConditionedField(
            planes, coarse_sdf, image_present.any(dim=1, keepdim=True)
        )

    def decode_tokens(
        self, memory: torch.Tensor, padding: torch.Tensor
    ) -> torch.Tensor:
        """Convert encoded condition tokens and their padding mask into planes."""
        if padding.all(dim=1).any():
            raise ValueError(
                "Each example needs at least one image or a nonempty prompt"
            )
        batch = memory.shape[0]
        queries = self.plane_queries.expand(batch, -1, -1)
        if self.config.architecture == "shared":
            features = self.refine_planes(queries, self.input_norm(memory), padding)
        else:
            features = self.fusion(queries, memory, memory_key_padding_mask=padding)
        size = self.config.plane_tokens
        planes = self.plane_projection(features).reshape(batch * 3, size, size, -1)
        planes = self.plane_refinement(planes.permute(0, 3, 1, 2))
        planes = self.plane_upsampler(planes)
        return planes.reshape(
            batch,
            3,
            self.config.plane_channels,
            self.config.plane_size,
            self.config.plane_size,
        )

    def refine_planes(self, features, memory, padding):
        reads = self.config.condition_reads
        blocks_per_read = self.config.fusion_layers // reads
        for index, block in enumerate(self.fusion.layers):
            if index % blocks_per_read == 0:
                queries = self.query_norm(features) if reads > 1 else features
                read, _ = self.read_inputs(
                    queries,
                    memory,
                    memory,
                    key_padding_mask=padding,
                    need_weights=False,
                )
                features = features + read
            features = block(features)
        return self.plane_norm(features)

    @staticmethod
    def point_features(planes: torch.Tensor, points: torch.Tensor) -> torch.Tensor:
        coordinates = torch.stack(
            (points[..., [0, 1]], points[..., [0, 2]], points[..., [1, 2]]), dim=1
        )
        features = F.grid_sample(
            planes.flatten(0, 1),
            coordinates.flatten(0, 1).unsqueeze(2),
            align_corners=True,
            padding_mode="border",
        )
        features = features.reshape(points.shape[0], -1, points.shape[1]).transpose(
            1, 2
        )
        return torch.cat((features, points), dim=-1)

    def sdf(self, planes: torch.Tensor, points: torch.Tensor) -> torch.Tensor:
        residual = self.sdf_head(self.field_features(planes, points)).squeeze(-1)
        if isinstance(planes, ImageConditionedField):
            coordinates = points[..., [2, 1, 0]][:, :, None, None]
            coarse = F.grid_sample(
                planes.coarse_sdf,
                coordinates,
                align_corners=True,
                padding_mode="border",
            )[:, 0, :, 0, 0]
            residual_scale = 0.06
            corrected = coarse + residual_scale * (residual / residual_scale).tanh()
            return torch.where(planes.has_images, corrected, residual)
        return residual

    def material(self, planes: torch.Tensor, points: torch.Tensor) -> torch.Tensor:
        return self.material_with_features(planes, points)[0]

    def material_plane_adjustment(self, planes):
        base = planes if isinstance(planes, torch.Tensor) else planes.planes
        pooled = F.adaptive_avg_pool2d(
            base.flatten(0, 1), self.config.material_residual_side
        )
        adjustment = self.material_plane_residual(pooled).unflatten(0, base.shape[:2])
        if self.material_photo_reader is not None:
            adjustment = adjustment + planes.material_photo_adjustment
        return adjustment

    def material_with_features(self, planes, points):
        features = self.field_features(planes, points)
        logits = self.material_head(features)
        if self.material_plane_residual is not None:
            base = planes if isinstance(planes, torch.Tensor) else planes.planes
            delta = self.material_plane_adjustment(planes).flatten(0, 1)
            delta = F.interpolate(
                delta, size=base.shape[-2:], mode="bilinear", align_corners=True
            )
            corrected = base + delta.reshape_as(base)
            color_field = (
                corrected
                if isinstance(planes, torch.Tensor)
                else replace(planes, planes=corrected)
            )
            features = self.field_features(color_field, points)
            color_logits = self.material_head(features)[..., :3]
            logits = torch.cat((color_logits, logits[..., 3:]), dim=-1)
        if self.material_rgb_residual is not None:
            color = logits[..., :3]
            residual = self.material_rgb_residual(torch.cat((features, color), dim=-1))
            if self.material_color_query is not None:
                residual = residual + self.material_color_query(
                    features, points, color, planes.material_color_memory
                )
            logits = torch.cat((color + residual, logits[..., 3:]), dim=-1)
        return logits.sigmoid(), features

    def field_features(
        self, planes: torch.Tensor, points: torch.Tensor
    ) -> torch.Tensor:
        features = self.point_features(
            planes.planes
            if isinstance(planes, (ImageConditionedField, PixelConditionedField))
            else planes,
            points,
        )
        if isinstance(planes, PixelConditionedField):
            features = torch.cat((features, sample_pixels(planes, points)), dim=-1)
        return (
            self.field(features) if self.config.architecture == "shared" else features
        )
