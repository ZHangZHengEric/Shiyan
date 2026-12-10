"""Block-autoregressive generation of continuous video and audio latents."""

import math
from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .frame_delta import apply_frame_components, expand_regions

FPS = 24
SAMPLE_RATE = 24_000
FRAMES = 4
SAMPLES = SAMPLE_RATE * FRAMES // FPS
BASE_SIZES = {"landscape": (144, 256), "portrait": (256, 144), "square": (192, 192)}
# The order and IDs are defined by Shiyan's shared text tokenizer.
VIDEO_MARKERS = (("<|vision_start|>", 16), ("<|video|>", 19), ("<|vision_end|>", 17))
VIDEO_STRIDE = 16


@dataclass(frozen=True)
class VideoSpec:
    width: int
    height: int

    def __post_init__(self):
        if min(self.width, self.height) < 1:
            raise ValueError("video width and height must be positive")

    @property
    def aspect(self):
        if self.width == self.height:
            return "square"
        return "landscape" if self.width > self.height else "portrait"

    @property
    def grid(self):
        return ((self.height + VIDEO_STRIDE - 1) // VIDEO_STRIDE,
                (self.width + VIDEO_STRIDE - 1) // VIDEO_STRIDE)

    @classmethod
    def from_frames(cls, frames):
        return cls(frames.shape[-1], frames.shape[-2])

    def features(self):
        rows, cols = self.grid
        return (math.log2(self.width / 512), math.log2(self.height / 288),
                math.log2(cols / 32), math.log2(rows / 18))

    def bucket(self):
        candidates = (i for i, spec in enumerate(VIDEO_FORMATS) if spec.aspect == self.aspect)
        return min(candidates, key=lambda i: math.log(self.width / VIDEO_FORMATS[i].width) ** 2
                   + math.log(self.height / VIDEO_FORMATS[i].height) ** 2)


VIDEO_FORMATS = tuple(VideoSpec(w, h) for w, h in (
    (512, 288), (288, 512), (384, 384), (640, 360), (360, 640), (360, 360),
    (854, 480), (480, 854), (640, 480), (480, 640), (480, 480),
    (1280, 720), (720, 1280), (960, 720), (720, 960), (720, 720),
    (1920, 1080), (1080, 1920), (1440, 1080), (1080, 1440), (1080, 1080),
    (480, 360), (360, 480), (960, 540), (540, 960), (1080, 1350), (1350, 1080),
    (1920, 800), (1920, 960), (1620, 1080), (1080, 1620),
    (2560, 1440), (1440, 2560), (1440, 1440), (3840, 2160), (2160, 3840), (2160, 2160),
))


def video_chunk_blocks(grid: tuple[int, int], nominal: int) -> int:
    native_cells = 18 * 32
    return max(1, min(nominal, nominal * native_cells // math.prod(grid)))


@dataclass(frozen=True)
class Config:
    width: int = 1024
    layers: int = 16
    heads: int = 16
    kv_heads: int = 4
    experts: int = 16
    top_k: int = 2
    expert_width: int = 1152
    vocab_size: int = 32768
    latent: int = 128
    codec_width: int = 32
    head_width: int = 64
    components: int = 4
    max_positions: int = 4096
    architecture: str = "block_v2"
    video_width: int = 512
    spatial_rank: int = 32
    motion_dim: int = 4
    input_motion: bool = True
    spatial_pooling: bool = True
    position_encoding: str = "rope"
    global_every: int = 4
    local_window: int = 64
    visual_head: str = "basis"
    flow_width: int = 640
    flow_depth: int = 12
    adaptive_resolution: bool = False
    flow_previous_grid: bool = False
    flow_spatial_attention: bool = False
    flow_cnn_spatial_layer: int = 0
    flow_frame_deltas: bool = False
    flow_seed_velocity: bool = True

    @classmethod
    def flow_video(cls, *, adaptive_resolution=True, previous_grid=True, spatial_attention=True,
                   cnn_spatial_layer=0):
        return cls(width=2048, heads=32, kv_heads=8, expert_width=448,
                   motion_dim=0, visual_head="flow", adaptive_resolution=adaptive_resolution,
                   flow_previous_grid=previous_grid, flow_spatial_attention=spatial_attention,
                   flow_cnn_spatial_layer=cnn_spatial_layer)

    @property
    def detail_video(self) -> bool:
        return self.architecture == "block_v2"

    @property
    def video_channels(self) -> int:
        return 2 * self.video_width if self.detail_video else self.latent

    @classmethod
    def from_checkpoint(cls, fields):
        return cls(**{"architecture": "legacy", "motion_dim": 0, "input_motion": False,
                      "spatial_pooling": False, "position_encoding": "learned", "flow_seed_velocity": False, **fields})

    @classmethod
    def small(cls):
        return cls(width=128, layers=4, heads=4, kv_heads=2, experts=4, expert_width=192,
                   latent=32, codec_width=16, head_width=32, video_width=128, spatial_rank=4,
                   global_every=2, local_window=4)


@dataclass
class Block:
    video: Tensor  # [batch, height, width, latent]
    audio: Tensor  # [batch, 2, latent]
    has_audio: Tensor  # [batch], bool
    has_video: Tensor | None = None  # [batch], bool; default is present
    spec: VideoSpec | None = None


@dataclass
class CodecState:
    video: Tensor | None = None
    audio: Tensor | None = None
    super_resolution: Tensor | None = None


class SparseMLP(nn.Module):
    def __init__(self, config: Config):
        super().__init__()
        self.top_k = config.top_k
        self.router = nn.Linear(config.width, config.experts, bias=False)
        self.expert_count = config.experts
        if config.detail_video:
            self.experts = nn.ModuleList()
            for _ in range(config.experts):
                up = nn.Linear(config.width, 2 * config.expert_width, bias=False)
                down = nn.Linear(config.expert_width, config.width, bias=False)
                nn.init.normal_(up.weight, std=config.width ** -0.5)
                nn.init.normal_(down.weight, std=config.expert_width ** -0.5)
                self.experts.append(nn.ModuleList((up, down)))
        else:
            self.up = nn.Parameter(torch.empty(config.experts, 2 * config.expert_width, config.width))
            self.down = nn.Parameter(torch.empty(config.experts, config.width, config.expert_width))
            nn.init.normal_(self.up, std=config.width ** -0.5)
            nn.init.normal_(self.down, std=config.expert_width ** -0.5)

    def forward(self, x: Tensor):
        flat = x.flatten(0, 1)
        scores, choices = self.router(flat).float().topk(self.top_k, dim=-1)
        weights = scores.softmax(dim=-1).to(x.dtype)
        routes = choices.flatten()
        ordered = routes.argsort()
        counts = torch.bincount(routes, minlength=self.expert_count).tolist()
        ordered_inputs = flat.index_select(0, ordered // self.top_k)
        selected, offset = [], 0
        for expert, count in enumerate(counts):
            if count:
                inputs = ordered_inputs[offset:offset + count]
                if hasattr(self, "experts"):
                    up_projection, down_projection = self.experts[expert]
                    gate, values = up_projection(inputs).chunk(2, dim=-1)
                    selected.append(down_projection(F.silu(gate) * values))
                else:
                    gate, values = F.linear(inputs, self.up[expert]).chunk(2, dim=-1)
                    selected.append(F.linear(F.silu(gate) * values, self.down[expert]))
                offset += count
        dispatch = torch.cat(selected)
        dispatch = torch.empty_like(dispatch).index_copy(0, ordered, dispatch)
        return (dispatch.view(*weights.shape, -1) * weights.unsqueeze(-1)).sum(1).view_as(x)


class Layer(nn.Module):
    def __init__(self, config: Config, window: int | None = None):
        super().__init__()
        self.heads = config.heads
        self.kv_heads = config.kv_heads
        self.head_dim = config.width // config.heads
        self.kv_width = self.kv_heads * self.head_dim
        self.qkv = nn.Linear(config.width, config.width + 2 * self.kv_width, bias=False)
        self.output = nn.Linear(config.width, config.width, bias=False)
        self.attention_norm = nn.RMSNorm(config.width)
        self.expert_norm = nn.RMSNorm(config.width)
        self.mlp = SparseMLP(config)
        self.window = window

    def attend(self, q: Tensor, k: Tensor, v: Tensor, past_length: int):
        if q.size(2) == 1 and (self.window is None or k.size(2) <= self.window):
            return F.scaled_dot_product_attention(q, k, v)
        if self.window is None and past_length == 0:
            return F.scaled_dot_product_attention(q, k, v, is_causal=True)
        if self.window is not None and k.size(2) <= self.window and past_length == 0:
            return F.scaled_dot_product_attention(q, k, v, is_causal=True)
        if self.window is not None and past_length == 0 and q.size(2) >= 2 * self.window and q.is_cuda:
            return self.attend_local_batches(q, k, v, self.window)

        # A local query tile only needs its own keys and at most window-1 older keys.
        tile_size = self.window or q.size(2)
        tiles = []
        for start in range(0, q.size(2), tile_size):
            end = min(start + tile_size, q.size(2))
            key_end = past_length + end
            key_start = max(0, past_length + start - self.window + 1) if self.window else 0
            queries = torch.arange(past_length + start, key_end, device=q.device)[:, None]
            keys = torch.arange(key_start, key_end, device=q.device)
            allowed = keys <= queries
            if self.window is not None:
                allowed = allowed & (keys > queries - self.window)
            tiles.append(F.scaled_dot_product_attention(
                q[:, :, start:end], k[:, :, key_start:key_end], v[:, :, key_start:key_end],
                attn_mask=allowed,
            ))
        return torch.cat(tiles, dim=2)

    @staticmethod
    def attend_local_batches(q: Tensor, k: Tensor, v: Tensor, window: int):
        batch, heads, length, width = q.shape
        tiles = (length + window - 1) // window
        padding = tiles * window - length
        left = window - 1
        key_width = 2 * window - 1
        queries = F.pad(q, (0, 0, 0, padding)).view(batch, heads, tiles, window, width)
        queries = queries.transpose(1, 2).reshape(batch * tiles, heads, window, width)

        def key_tiles(values):
            values = F.pad(values, (0, 0, left, padding)).unfold(2, key_width, window)
            return values.permute(0, 2, 1, 4, 3).reshape(batch * tiles, heads, key_width, width)

        q_index = torch.arange(window, device=q.device)[None, :, None]
        k_index = torch.arange(key_width, device=q.device)[None, None, :]
        tile_starts = torch.arange(tiles, device=q.device)[:, None, None] * window
        allowed = (k_index >= q_index) & (k_index <= q_index + left) & (tile_starts + k_index >= left)
        mask = allowed.expand(batch, -1, -1, -1).reshape(batch * tiles, 1, window, key_width)
        output = F.scaled_dot_product_attention(queries, key_tiles(k), key_tiles(v), attn_mask=mask)
        return output.view(batch, tiles, heads, window, width).transpose(1, 2).reshape(
            batch, heads, tiles * window, width,
        )[:, :, :length]

    def forward(self, x: Tensor, past=None, rotary=None):
        batch, length, width = x.shape
        q, k, v = self.qkv(self.attention_norm(x)).split((width, self.kv_width, self.kv_width), dim=-1)
        q = q.view(batch, length, self.heads, self.head_dim).transpose(1, 2)
        k = k.view(batch, length, self.kv_heads, self.head_dim).transpose(1, 2)
        v = v.view(batch, length, self.kv_heads, self.head_dim).transpose(1, 2)
        if rotary is not None:
            cos, sin = rotary
            q = self.rotate(q, cos, sin)
            k = self.rotate(k, cos, sin)
        if past is not None:
            k = torch.cat((past[0], k), dim=2)
            v = torch.cat((past[1], v), dim=2)
        repeat = self.heads // self.kv_heads
        attended = self.attend(
            q, k.repeat_interleave(repeat, dim=1), v.repeat_interleave(repeat, dim=1),
            k.size(2) - length,
        )
        x = x + self.output(attended.transpose(1, 2).reshape_as(x))
        if self.window is not None:
            start = max(0, k.size(2) - self.window + 1)
            k, v = k[:, :, start:].contiguous(), v[:, :, start:].contiguous()
        return x + self.mlp(self.expert_norm(x)), (k, v)

    @staticmethod
    def rotate(x: Tensor, cos: Tensor, sin: Tensor):
        first, second = x.chunk(2, dim=-1)
        cos, sin = cos.to(x.dtype), sin.to(x.dtype)
        return torch.cat((first * cos - second * sin, second * cos + first * sin), dim=-1)


@torch.compile(fullgraph=True, dynamic=True)
def _three_frame_update(window: Tensor, weight: Tensor, bias: Tensor) -> Tensor:
    """Compute the causal depthwise stencil with BF16 inputs and FP32 accumulation."""
    length = window.shape[2] - 2
    window = window.to(torch.bfloat16).float()
    a, b, c = weight.to(torch.bfloat16).float().view(1, -1, 3, 1, 1).split(1, dim=2)
    bias = bias.to(torch.bfloat16).float().view(1, -1, 1, 1, 1)
    update = window[:, :, :length] * a + window[:, :, 1:length + 1] * b + window[:, :, 2:] * c
    return (update + bias).to(torch.bfloat16)


class CausalVideoFilter(nn.Module):
    """A residual temporal filter with two frames of history at the input resolution."""

    def __init__(self, channels: int):
        super().__init__()
        self.filter = nn.Conv3d(channels, channels, (3, 1, 1), groups=channels)
        self.use_fused = False

    def forward(self, frames: Tensor, state: Tensor | None):
        if state is None:
            state = frames.new_zeros((*frames.shape[:2], 2, *frames.shape[-2:]))
        window = torch.cat((state, frames), dim=2)
        if (self.use_fused and window.is_cuda and torch.is_autocast_enabled("cuda")
                and torch.get_autocast_dtype("cuda") == torch.bfloat16):
            update = _three_frame_update(window, self.filter.weight, self.filter.bias)
        else:
            update = self.filter(window)
        return frames + update, window[:, :, -2:].contiguous()


class VideoCodec(nn.Module):
    def __init__(self, config: Config):
        super().__init__()
        channels = config.codec_width
        self.encoder_filter = CausalVideoFilter(3)
        self.encoder = nn.Sequential(
            nn.Conv2d(3, channels, 4, 2, 1), nn.SiLU(),
            nn.Conv2d(channels, channels, 4, 2, 1), nn.SiLU(),
            nn.Conv2d(channels, channels, 4, 2, 1), nn.SiLU(),
            nn.Conv2d(channels, channels, 4, 2, 1), nn.SiLU(),
        )
        self.pack_frames = nn.Conv2d(channels * FRAMES, config.latent, 1)
        self.decoder = nn.Sequential(
            nn.Conv2d(config.latent, channels * FRAMES, 1), nn.SiLU(),
            nn.ConvTranspose2d(channels * FRAMES, channels, 4, 2, 1), nn.SiLU(),
            nn.ConvTranspose2d(channels, channels, 4, 2, 1), nn.SiLU(),
            nn.ConvTranspose2d(channels, channels, 4, 2, 1), nn.SiLU(),
            nn.ConvTranspose2d(channels, 3 * FRAMES, 4, 2, 1),
        )
        self.decoder_filter = CausalVideoFilter(3)

    def encode(self, video: Tensor, state: Tensor | None):
        batch, frames, channels, height, width = video.shape
        filtered, state = self.encoder_filter(video.transpose(1, 2), state)
        x = self.encoder(filtered.transpose(1, 2).reshape(batch * frames, channels, height, width))
        x = x.reshape(batch, -1, *x.shape[-2:])
        return self.pack_frames(x).permute(0, 2, 3, 1), state

    def decode(self, latent: Tensor, state: Tensor | None):
        x = self.decoder(latent.permute(0, 3, 1, 2))
        video = x.reshape(len(x), FRAMES, 3, *x.shape[-2:]).transpose(1, 2)
        video, state = self.decoder_filter(video, state)
        return video.transpose(1, 2).sigmoid(), state


class DetailVideoCodec(nn.Module):
    """Two latent time positions at the native output resolution."""

    stride = VIDEO_STRIDE

    def __init__(self, config: Config):
        super().__init__()
        channels = config.codec_width
        self.frame_width = config.video_width // 2
        frequencies = torch.arange(self.stride, dtype=torch.float32)
        terms = (frequencies[:, None] * (frequencies + 0.5) * math.pi / self.stride).cos()
        terms = terms * math.sqrt(2 / self.stride)
        terms[0] /= math.sqrt(2)
        order = sorted(((y, x) for y in range(self.stride) for x in range(self.stride)),
                       key=lambda pair: (sum(pair), max(pair), pair))
        color = F.normalize(torch.tensor([[1., 1., 1.], [1., -1., 0.], [1., 1., -2.]]), dim=1)
        luminance = self.frame_width // 2
        chroma = (self.frame_width - luminance) // 2
        counts = (luminance, chroma, self.frame_width - luminance - chroma)
        basis = [color[channel, :, None, None] * terms[y, :, None] * terms[x, None, :]
                 for channel, count in enumerate(counts) for y, x in order[:count]]
        self.register_buffer("basis", torch.stack(basis), persistent=False)
        self.encoder_filter = CausalVideoFilter(3)
        self.encoder = nn.Sequential(
            nn.Conv2d(3, channels, 5, 2, 2), nn.SiLU(),
            nn.Conv2d(channels, channels, 3, 2, 1), nn.SiLU(),
        )
        self.pack_frames = nn.Conv2d(channels, self.frame_width, 4, 4)
        self.decoder_in = nn.Conv2d(3, channels, 3, padding=1)
        self.decoder_filter = CausalVideoFilter(channels)
        self.decoder_out = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1), nn.SiLU(),
            nn.Conv2d(channels, 3, 3, padding=1),
        )
        for layer in (self.encoder_filter.filter, self.pack_frames, self.decoder_out[-1]):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def pad_frames(self, frames: Tensor):
        height, width = frames.shape[-2:]
        pad = (0, -width % self.stride, 0, -height % self.stride)
        if not any(pad):
            return frames
        return F.pad(frames.flatten(0, 1), pad, mode="replicate").unflatten(0, frames.shape[:2])

    def _encode_frames(self, frames: Tensor, state: Tensor | None):
        frames = self.pad_frames(frames)
        filtered, state = self.encoder_filter(frames.transpose(1, 2), state)
        flat = filtered.transpose(1, 2).flatten(0, 1) - 0.5
        coefficients = F.conv2d(flat, self.basis, stride=self.stride)
        coefficients = coefficients + self.pack_frames(self.encoder(flat))
        return coefficients, state

    def encode(self, frames: Tensor, state: Tensor | None):
        batch = frames.size(0)
        coefficients, state = self._encode_frames(frames, state)
        return coefficients.reshape(batch, -1, *coefficients.shape[-2:]).permute(0, 2, 3, 1), state

    def encode_blocks(self, frames: Tensor, state: Tensor | None):
        batch, count = frames.shape[:2]
        if not count or count % FRAMES:
            raise ValueError("frame sequence must contain complete blocks")
        coefficients, state = self._encode_frames(frames, state)
        grid = coefficients.reshape(batch, count // FRAMES, FRAMES * self.frame_width, *coefficients.shape[-2:])
        return grid.permute(0, 1, 3, 4, 2), state

    def decode(self, latent: Tensor, state: Tensor | None):
        return self.decode_blocks(latent.unsqueeze(1), state)

    def _decoder_inputs(self, coefficients: Tensor):
        rgb = F.conv_transpose2d(coefficients, self.basis, stride=self.stride) + 0.5
        return rgb, self.decoder_in(rgb)

    def decoder_state_from_tail(self, latent: Tensor) -> Tensor:
        batch, height, width, _ = latent.shape
        tail = latent[..., -2 * self.frame_width:].permute(0, 3, 1, 2)
        _, features = self._decoder_inputs(tail.reshape(batch * 2, self.frame_width, height, width))
        return features.reshape(batch, 2, *features.shape[1:]).transpose(1, 2).contiguous()

    def decode_blocks(self, latents: Tensor, state: Tensor | None):
        batch, blocks, height, width, _ = latents.shape
        frames = blocks * FRAMES
        coefficients = latents.permute(0, 1, 4, 2, 3).reshape(batch * frames, self.frame_width, height, width)
        rgb, features = self._decoder_inputs(coefficients)
        features = features.reshape(batch, frames, -1, *rgb.shape[-2:])
        features, state = self.decoder_filter(features.transpose(1, 2), state)
        residual = self.decoder_out(F.silu(features.transpose(1, 2).flatten(0, 1)))
        return (rgb + residual).reshape(batch, frames, 3, *rgb.shape[-2:]), state


class CausalAudioFilter(nn.Module):
    def __init__(self):
        super().__init__()
        self.filter = nn.Conv1d(1, 1, 5)

    def forward(self, audio: Tensor, state: Tensor | None):
        if state is None:
            state = audio.new_zeros((len(audio), 1, 4))
        window = torch.cat((state, audio), dim=-1)
        return audio + self.filter(window), window[..., -4:].contiguous()


class AudioCodec(nn.Module):
    def __init__(self, config: Config):
        super().__init__()
        strides = (5, 5, 4, 4, 5)
        channels = (1, *([config.codec_width] * 4), config.latent)
        self.encoder_filter = CausalAudioFilter()
        self.decoder_filter = CausalAudioFilter()
        encoder, decoder = [], []
        for i, stride in enumerate(strides):
            encoder += [nn.Conv1d(channels[i], channels[i + 1], stride, stride), nn.SiLU()]
        for i in reversed(range(len(strides))):
            stride = strides[i]
            decoder += [nn.ConvTranspose1d(channels[i + 1], channels[i], stride, stride), nn.SiLU()]
        self.encoder = nn.Sequential(*encoder[:-1])
        self.decoder = nn.Sequential(*decoder[:-1])

    def encode(self, audio: Tensor, state: Tensor | None):
        x, state = self.encoder_filter(audio.unsqueeze(1), state)
        return self.encoder(x).transpose(1, 2), state

    def decode(self, latent: Tensor, state: Tensor | None):
        x, state = self.decoder_filter(self.decoder(latent.transpose(1, 2)), state)
        return x.squeeze(1).tanh(), state

    def decoder_state_from_tail(self, latent: Tensor) -> Tensor:
        # The synthesis layers use kernel size equal to stride, so the last latent
        # produces the last four pre-filter audio samples independently.
        return self.decoder(latent[:, -1:].transpose(1, 2))[..., -4:].contiguous()


class SuperResolution(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.stem = nn.Conv2d(3, channels, 3, padding=1)
        self.temporal = CausalVideoFilter(channels)
        self.upsample = nn.Sequential(nn.Conv2d(channels, 12, 3, padding=1), nn.PixelShuffle(2))

    def forward(self, video: Tensor, state: Tensor | None):
        batch, frames, channels, height, width = video.shape
        flat = video.reshape(batch * frames, channels, height, width)
        features = self.stem(flat).reshape(batch, frames, -1, height, width)
        filtered, state = self.temporal(features.transpose(1, 2), state)
        filtered = filtered.transpose(1, 2).reshape(batch * frames, -1, height, width)
        residual = self.upsample(F.silu(filtered))
        base = F.interpolate(flat, scale_factor=2, mode="bilinear", align_corners=False)
        result = base + residual
        return result.reshape(batch, frames, channels, height * 2, width * 2), state


def coordinates(height: int, width: int, like: Tensor) -> Tensor:
    y = torch.linspace(-1, 1, height, device=like.device, dtype=like.dtype)
    x = torch.linspace(-1, 1, width, device=like.device, dtype=like.dtype)
    yy, xx = torch.meshgrid(y, x, indexing="ij")
    return torch.stack((yy, xx), dim=-1)


class BlockEmbedding(nn.Module):
    def __init__(self, config: Config):
        super().__init__()
        visual_width = config.width * 3 // 4
        self.spatial_pooling = config.detail_video and config.spatial_pooling
        if not self.spatial_pooling:
            self.queries = nn.Parameter(torch.randn(8, config.head_width) * 0.02)
            self.keys = nn.Linear(config.video_channels + 2, config.head_width)
        self.values = nn.Linear(config.video_channels, visual_width // 8)
        self.audio = nn.Linear(2 * config.latent + 1, config.width - visual_width)
        self.missing_video = nn.Parameter(torch.zeros(visual_width))
        self.norm = nn.LayerNorm(config.width)

    def forward(self, block: Block):
        batch, height, width, _ = block.video.shape
        if self.spatial_pooling:
            # Each row-major slot always represents the same part of the image.
            regions = (4, 2) if height > width else (2, 4)
            pooled = F.adaptive_avg_pool2d(block.video.permute(0, 3, 1, 2), regions)
            visual = self.values(pooled.permute(0, 2, 3, 1)).flatten(1)
        else:
            position = coordinates(height, width, block.video).expand(batch, -1, -1, -1)
            k = self.keys(torch.cat((block.video, position), dim=-1)).flatten(1, 2)
            v = self.values(block.video).flatten(1, 2)
            affinity = self.queries @ k.transpose(1, 2) * (k.size(-1) ** -0.5)
            visual = (affinity.softmax(dim=-1) @ v).flatten(1)
        if block.has_video is not None:
            visual = torch.where(block.has_video[:, None], visual, self.missing_video)
        has_audio = block.has_audio[:, None].to(block.audio.dtype)
        audio = self.audio(torch.cat((block.audio.flatten(1) * has_audio, has_audio), dim=-1))
        return self.norm(torch.cat((visual, audio), dim=-1))

    def sequence(self, blocks: Sequence[Block]):
        # Keep the large grids in small groups. The concatenated sequence only
        # contains one compact embedding per block.
        groups = []
        start = 0
        while start < len(blocks):
            stop = start + 1
            limit = video_chunk_blocks(blocks[start].video.shape[1:3], 16)
            while (stop < min(len(blocks), start + limit)
                   and blocks[stop].video.shape == blocks[start].video.shape):
                stop += 1
            groups.append(self._embed_group(blocks[start:stop]))
            start = stop
        return torch.cat(groups, dim=1)

    def _embed_group(self, blocks: Sequence[Block]):
        video = torch.stack([block.video for block in blocks], dim=1)
        audio = torch.stack([block.audio for block in blocks], dim=1)
        has_audio = torch.stack([block.has_audio for block in blocks], dim=1)
        has_video = torch.stack([block.has_video if block.has_video is not None else
                                 torch.ones_like(block.has_audio) for block in blocks], dim=1)
        values = Block(video.flatten(0, 1), audio.flatten(0, 1), has_audio.flatten(), has_video.flatten())
        return self(values).unflatten(0, video.shape[:2])


@dataclass
class BasisMotion:
    coefficients: Tensor  # [batch, component, spatial_rank]
    noise_map: Tensor  # [batch, component, motion_dim, spatial_rank]
    basis: Tensor  # [spatial_rank, grid_height * grid_width * channels]
    grid: Tensor  # [grid_height, grid_width, channels]

    def expand(self, coefficients: Tensor) -> Tensor:
        return (coefficients @ self.basis).reshape(*coefficients.shape[:-1], *self.grid.shape) + self.grid

    def draw(self, rows: Tensor, components: Tensor, temperature: float,
             generator: torch.Generator | None) -> Tensor:
        coefficients = self.coefficients[rows, components]
        if temperature > 0:
            directions = self.noise_map[rows, components]
            variable = torch.randn(directions.shape[:2], device=coefficients.device,
                                   dtype=coefficients.dtype, generator=generator)
            coefficients = coefficients + temperature * (variable[:, :, None] * directions).sum(1)
        return self.expand(coefficients)


@dataclass
class Distribution:
    logits: Tensor
    video_mean: Tensor | None
    video_scale: Tensor
    audio_mean: Tensor
    audio_scale: Tensor
    video_direction: Tensor | None = None
    video_shared_scale: Tensor | None = None
    motion: BasisMotion | None = None
    sample_video_noise: bool = True

    def sample(self, stochastic: bool, *, temperature: float = 1.0,
               generator: torch.Generator | None = None, audio_enabled: bool = True) -> Block:
        if not math.isfinite(temperature) or temperature < 0:
            raise ValueError("temperature must be finite and nonnegative")
        stochastic = stochastic and temperature > 0
        if stochastic:
            logits = self.logits.float()
            logits = (logits - logits.amax(-1, keepdim=True)) / max(temperature, 1e-6)
            weights = logits.softmax(-1)
            component = torch.multinomial(weights, 1, generator=generator).squeeze(1)
        else:
            component = self.logits.argmax(-1)
        rows = torch.arange(len(component), device=component.device)
        if self.motion is None:
            video = self.video_mean[rows, component]
        else:
            video = self.motion.draw(rows, component, temperature if stochastic else 0, generator)
        audio = self.audio_mean[rows, component]
        if stochastic and self.sample_video_noise:
            pixel_noise = torch.randn(video.shape, dtype=video.dtype, device=video.device, generator=generator)
            video_noise = pixel_noise * self.video_scale[rows, component]
            if self.video_direction is not None:
                common = torch.randn((len(component), 1, 1, 1), dtype=video.dtype, device=video.device,
                                     generator=generator)
                scale = self.video_shared_scale[rows, component, None, None, None]
                video_noise = video_noise + common * scale * self.video_direction
            video = (video + temperature * video_noise).to(video.dtype)
        if stochastic and audio_enabled:
            noise = torch.randn(audio.shape, dtype=audio.dtype, device=audio.device, generator=generator)
            audio = (audio + temperature * noise * self.audio_scale[rows, component]).to(audio.dtype)
        if not audio_enabled:
            audio = torch.zeros_like(audio)
        has_audio = torch.full_like(component, audio_enabled, dtype=torch.bool)
        return Block(video, audio, has_audio)


class Heads(nn.Module):
    def __init__(self, config: Config):
        super().__init__()
        channels = config.head_width
        self.components = config.components
        self.logits = nn.Linear(config.width, config.components)
        self.visual_condition = nn.Linear(config.width, channels)
        self.visual_positions = nn.Linear(2, channels)
        self.visual = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1), nn.SiLU(),
            nn.Conv2d(channels, 2 * config.components * config.latent, 1),
        )
        self.audio = nn.Sequential(
            nn.Linear(config.width, channels), nn.SiLU(),
            nn.Linear(channels, 2 * 2 * config.components * config.latent),
        )

    def forward(self, hidden: Tensor, grid: tuple[int, int]) -> Distribution:
        height, width = grid
        visual = self.visual_condition(hidden)[:, None, None] + self.visual_positions(
            coordinates(height, width, hidden),
        )
        visual = self.visual(F.silu(visual).permute(0, 3, 1, 2))
        visual = visual.reshape(len(hidden), self.components, 2, -1, height, width)
        video_mean, video_scale = visual.permute(0, 1, 2, 4, 5, 3).unbind(dim=2)
        audio = self.audio(hidden).reshape(len(hidden), self.components, 2, 2, -1)
        audio_mean, audio_scale = audio.unbind(dim=2)
        return Distribution(
            self.logits(hidden), video_mean, F.softplus(video_scale) + 0.01,
            audio_mean, F.softplus(audio_scale) + 0.01,
        )


class InputMotion(nn.Module):
    def __init__(self, width: int, size: int):
        super().__init__()
        self.size = size
        self.project = nn.Linear(size, width, bias=False)
        self.gate = nn.Linear(width, 1)
        self.posterior = nn.Sequential(nn.Linear(2 * width, 128), nn.SiLU(), nn.Linear(128, 2 * size))
        nn.init.zeros_(self.gate.weight)
        nn.init.constant_(self.gate.bias, -1.5)
        nn.init.zeros_(self.posterior[-1].weight)
        nn.init.zeros_(self.posterior[-1].bias)

    def condition(self, current: Tensor, latent: Tensor):
        return current + self.gate(current).sigmoid() * self.project(latent)

    def infer(self, current: Tensor, temperature: float, generator: torch.Generator | None):
        if not temperature:
            return current
        latent = torch.randn((*current.shape[:-1], self.size), device=current.device,
                             dtype=current.dtype, generator=generator)
        return self.condition(current, latent * temperature)

    def teacher(self, current: Tensor, target: Tensor, active: Tensor):
        mean, log_scale = self.posterior(torch.cat((current.detach(), target.detach()), dim=-1)).float().chunk(2, -1)
        log_scale = log_scale.clamp(-4, 2)
        latent = mean + log_scale.exp() * torch.randn_like(mean)
        kl = 0.5 * (mean.square() + (2 * log_scale).expm1() - 2 * log_scale).mean(-1)
        return self.condition(current, (latent * active.unsqueeze(-1)).to(current.dtype)), kl * active


class GridResidual(nn.Module):
    def __init__(self, width: int, channels: int, hidden: int = 32):
        super().__init__()
        self.feature = nn.Conv2d(channels, hidden, 1)
        self.context = nn.Linear(width, hidden)
        self.position = nn.Linear(2, hidden, bias=False)
        self.refine = nn.Sequential(nn.Conv2d(hidden, hidden, 3, padding=1), nn.SiLU(),
                                    nn.Conv2d(hidden, channels, 1))
        nn.init.zeros_(self.refine[-1].weight)
        nn.init.zeros_(self.refine[-1].bias)

    def forward(self, base: Tensor, hidden: Tensor):
        height, width = base.shape[1:3]
        position = self.position(coordinates(height, width, base)).permute(2, 0, 1)
        context = self.context(hidden)[:, :, None, None]
        features = self.feature(base.permute(0, 3, 1, 2)) + context + position
        return base + self.refine(F.silu(features)).permute(0, 2, 3, 1)


@dataclass
class SpatialMemory:
    keys: Tensor
    values: Tensor
    positions: Tensor

    def join(self, other: "SpatialMemory") -> "SpatialMemory":
        return SpatialMemory(torch.cat((self.keys, other.keys), dim=2),
                             torch.cat((self.values, other.values), dim=2),
                             torch.cat((self.positions, other.positions)))


class SpatialMemoryBuffer:
    """Append projected spatial features in place during streaming generation."""

    def __init__(self, capacity: int):
        self.capacity = capacity
        self.length = 0
        self.storage = None

    def append(self, memory: SpatialMemory):
        if self.storage is None:
            shape = (*memory.keys.shape[:2], self.capacity, memory.keys.size(-1))
            self.storage = SpatialMemory(memory.keys.new_empty(shape), memory.values.new_empty(shape),
                                         memory.positions.new_empty(self.capacity))
        end = self.length + memory.positions.numel()
        target = slice(self.length, end)
        self.storage.keys[:, :, target].copy_(memory.keys)
        self.storage.values[:, :, target].copy_(memory.values)
        self.storage.positions[target].copy_(memory.positions)
        self.length = end

    def view(self) -> SpatialMemory | None:
        if self.storage is None:
            return None
        return SpatialMemory(self.storage.keys[:, :, :self.length], self.storage.values[:, :, :self.length],
                             self.storage.positions[:self.length])


class SpatialMemoryRead(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.query = nn.Linear(width, 256, bias=False)
        self.output = nn.Linear(256, width, bias=False)
        nn.init.zeros_(self.output.weight)

    def forward(self, features: Tensor, memory: SpatialMemory, *, before=None, reference_mask=None) -> Tensor:
        batch, rows, cols, _ = features.shape
        queries = self.query(features).reshape(batch, rows * cols, 4, 64).transpose(1, 2)
        keys = memory.keys.expand(batch, -1, -1, -1)
        values = memory.values.expand(batch, -1, -1, -1)
        allowed = None
        if before is not None:
            allowed = memory.positions[None, :] < before[:, None]
        if reference_mask is not None:
            with_reference = (memory.positions[None, :] >= 0) | reference_mask[:, None]
            allowed = with_reference if allowed is None else allowed & with_reference
        if allowed is not None:
            allowed = allowed[:, None, None, :]
        result = F.scaled_dot_product_attention(queries, keys, values, attn_mask=allowed)
        return self.output(result.transpose(1, 2).reshape(batch, rows, cols, 256))



class SpatialHistoryAttention(SpatialMemoryRead):
    def __init__(self, channels: int):
        super().__init__(128)
        self.key_value = nn.Linear(channels, 512, bias=False)
        self.position = nn.Linear(5, 512, bias=False)

    def prepare(self, grids: Sequence[Tensor], *, video_start: int | None = None) -> SpatialMemory:
        items, coordinates_per_item, positions = [], [], []
        for index, grid in enumerate(grids):
            position = coordinates(*grid.shape[1:3], grid)
            phase = index if video_start is None else (video_start + index) / 32
            source = position.new_tensor((math.sin(phase), math.cos(phase), float(video_start is not None)))
            source = source.expand(*position.shape[:-1], 3)
            coordinates_per_item.append(torch.cat((position, source), dim=-1).flatten(0, 1))
            items.append(grid.flatten(1, 2))
            timestamp = -1 if video_start is None else video_start + index
            positions.append(torch.full((items[-1].size(1),), timestamp, device=grid.device, dtype=torch.long))
        tagged = self.key_value(torch.cat(items, dim=1)) + self.position(torch.cat(coordinates_per_item))
        keys, values = tagged.reshape(len(tagged), -1, 2, 4, 64).permute(2, 0, 3, 1, 4).unbind()
        return SpatialMemory(keys, values, torch.cat(positions))

class RegionalVisualHead(nn.Module):
    """Expand eight regional vectors into a continuous grid in one forward pass."""

    def __init__(self, width: int, channels: int, *, coarse_attention_layers: int = 0,
                 reference_channels: int | None = None):
        super().__init__()
        self.regions = nn.Linear(width, 8 * 256)
        self.coarse = nn.Linear(256, 3 * 2 * 128)
        self.fine = nn.Linear(128, 3 * 4 * 128)
        self.position = nn.Linear(2, 128, bias=False)
        self.spatial = nn.Conv2d(128, 128, 3, padding=1)
        self.output = nn.Linear(128, channels)
        self.coarse_attention = nn.Sequential(*(
            nn.TransformerEncoderLayer(128, 4, dim_feedforward=256, dropout=0.0,
                                       activation="gelu", batch_first=True, norm_first=True)
            for _ in range(coarse_attention_layers)
        ))
        self.spatial_attention = (SpatialHistoryAttention(reference_channels)
                                    if reference_channels is not None else None)

    def forward(self, hidden: Tensor, grid: tuple[int, int], *, spatial_memory=None,
                spatial_before=None, reference_mask=None):
        if min(grid) < 1:
            raise ValueError("visual grid dimensions must be positive")
        batch = len(hidden)
        regions = F.silu(self.regions(hidden)).reshape(batch, 2, 4, 256)
        coarse = F.silu(self.coarse(regions)).reshape(batch, 2, 4, 3, 2, 128)
        coarse = coarse.permute(0, 1, 3, 2, 4, 5).reshape(batch, 6, 8, 128)
        if len(self.coarse_attention):
            tokens = (coarse + self.position(coordinates(6, 8, coarse))).flatten(1, 2)
            coarse = self.coarse_attention(tokens).reshape(batch, 6, 8, 128)
        if spatial_memory is not None:
            coarse = coarse + self.spatial_attention(coarse, spatial_memory, before=spatial_before,
                                                     reference_mask=reference_mask)
        rows, cols = (4, 3) if grid[0] == grid[1] else (3, 4)
        fine = self.fine(coarse).reshape(batch, 6, 8, rows, cols, 128)
        fine = fine.permute(0, 1, 3, 2, 4, 5).reshape(batch, 6 * rows, 8 * cols, 128)
        if grid[0] > grid[1]:
            fine = fine.transpose(1, 2)
        if fine.shape[1:3] != grid:
            fine = F.interpolate(fine.permute(0, 3, 1, 2), size=grid, mode="bilinear",
                                 align_corners=False).permute(0, 2, 3, 1)
        fine = fine + self.position(coordinates(*grid, fine))
        nearby = self.spatial(fine.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
        return self.output(F.silu(fine + nearby))


class SeedVelocityField(nn.Module):
    """Precondition a learned velocity and condition it on the block's initial noise."""

    def __init__(self, channels):
        super().__init__()
        self.skip_adjust = nn.Parameter(torch.zeros(5, channels))
        self.seed_weights = nn.Parameter(torch.zeros(40, channels))

    @staticmethod
    def interpolate(table, position):
        position = position.clamp(0, len(table) - 1)
        left = position.long()
        right = (left + 1).clamp_max(len(table) - 1)
        return torch.lerp(table[left].float(), table[right].float(), (position - left)[:, None])

    def forward(self, raw, state, t, initial_noise):
        t = t.float()
        variance_ratio = 0.14 ** 2
        variance = (1 - t).square() + variance_ratio * t.square()
        skip = ((variance_ratio * t - (1 - t)) / variance)[:, None]
        skip = skip + self.interpolate(self.skip_adjust, 4 * t)
        seed = self.interpolate(self.seed_weights, 40 * t)
        return (skip[:, None, None] * state.float()
                + ((1 - t) / variance)[:, None, None, None] * raw.float()
                + seed[:, None, None] * initial_noise.float())


class FlowVisualHead(nn.Module):
    def __init__(self, config: Config):
        super().__init__()
        width, channels = config.flow_width, config.video_channels
        self.channels = channels
        self.noise_std = 0.5
        self.motion_condition = None
        self.seed_velocity = SeedVelocityField(channels) if config.flow_seed_velocity else None
        self.condition = RegionalVisualHead(
            config.width, width, coarse_attention_layers=2,
            reference_channels=channels if config.flow_spatial_attention else None,
        )
        self.known_image = nn.Linear(channels, width, bias=False)
        self.previous_grid = nn.Linear(channels, width, bias=False) if config.flow_previous_grid else None
        if self.previous_grid is not None:
            nn.init.zeros_(self.previous_grid.weight)
        self.noise = nn.Linear(channels, width)
        self.time = nn.Sequential(nn.Linear(1, width), nn.SiLU(), nn.Linear(width, width))
        self.refine = nn.ModuleList(
            nn.Sequential(nn.GroupNorm(16, width), nn.Conv2d(width, width, 3, padding=1),
                          nn.SiLU(), nn.Conv2d(width, width, 3, padding=1))
            for _ in range(config.flow_depth)
        )
        for block in self.refine:
            nn.init.zeros_(block[-1].weight)
            nn.init.zeros_(block[-1].bias)
        self.output = nn.Linear(width, channels)
        self.cnn_spatial_layer = config.flow_cnn_spatial_layer
        self.cnn_spatial_attention = SpatialMemoryRead(width) if self.cnn_spatial_layer else None

        self.delta_grid = None
        if config.flow_frame_deltas:
            if config.width % 16 or channels % FRAMES:
                raise ValueError("frame delta head needs eight appearance/motion pairs and four frame channels")
            self.delta_grid = nn.Linear(config.width // 16, 9 * 8 * 3 * (channels // FRAMES), bias=False)
            nn.init.zeros_(self.delta_grid.weight)

    def frame_differences(self, hidden: Tensor, grid: tuple[int, int]) -> Tensor | None:
        if self.delta_grid is None:
            return None
        # The reconstruction compressor packs [appearance, motion] in each of eight regions.
        _, motion = hidden.unflatten(-1, (8, -1)).chunk(2, dim=-1)
        return expand_regions(self.delta_grid, motion, *grid)

    def _reference_memory(self, reference, spatial_memory):
        if spatial_memory is None and reference is not None and self.condition.spatial_attention is not None:
            return self.condition.spatial_attention.prepare((reference,))
        return spatial_memory

    def context(self, hidden, grid, reference, reference_mask=None, *, previous=None, spatial_memory=None,
                spatial_before=None):
        spatial_memory = self._reference_memory(reference, spatial_memory)
        condition = self.condition(hidden, grid, spatial_memory=spatial_memory, spatial_before=spatial_before,
                                   reference_mask=reference_mask)
        if reference is not None:
            features = self.known_image(reference)
            if reference_mask is not None:
                features = features * reference_mask[:, None, None, None]
            condition = condition + features
        if self.previous_grid is not None and previous is not None:
            condition = condition + self.previous_grid(previous)
        if self.motion_condition is not None:
            detail = self.motion_condition(hidden, condition, previous)
            return torch.cat((condition, detail), dim=-1)
        return condition

    def forward(self, context, latent, t, *, spatial_memory=None, spatial_before=None, reference_mask=None,
                frame_differences=None):
        detail = None
        if self.motion_condition is not None:
            context, detail = context.split((self.noise.out_features, self.channels), dim=-1)
        features = context + self.noise(latent.to(self.noise.weight.dtype)) + self.time(t[:, None].to(self.noise.weight.dtype))[:, None, None]
        features = features.permute(0, 3, 1, 2).contiguous(memory_format=torch.channels_last)
        for index, block in enumerate(self.refine, 1):
            features = features + 0.1 * block(features)
            if index == self.cnn_spatial_layer and spatial_memory is not None:
                read = self.cnn_spatial_attention(features.permute(0, 2, 3, 1), spatial_memory,
                                                  before=spatial_before, reference_mask=reference_mask)
                features = features + read.permute(0, 3, 1, 2)
        base = self.output(F.silu(features.permute(0, 2, 3, 1)))
        if detail is not None:
            base = base + detail
        if self.delta_grid is None:
            return base
        if frame_differences is None:
            raise ValueError("compute frame_differences from the regional condition before sampling")
        return apply_frame_components(base, frame_differences)

    def training_sample(self, hidden, target, reference, reference_mask, *, previous=None, spatial_memory=None,
                        spatial_before=None, return_error=False):
        draw = torch.rand(len(hidden), device=hidden.device, dtype=torch.float32)
        t = ((draw - 0.25) / 0.75).clamp_min(0)
        noise = torch.randn_like(target) * self.noise_std
        latent = torch.lerp(noise, target, t[:, None, None, None].to(target.dtype))
        spatial_memory = self._reference_memory(reference, spatial_memory)
        context = self.context(hidden, target.shape[1:3], reference, reference_mask, previous=previous,
                               spatial_memory=spatial_memory, spatial_before=spatial_before)
        raw = self(context, latent, t, spatial_memory=spatial_memory, spatial_before=spatial_before,
                   reference_mask=reference_mask, frame_differences=self.frame_differences(hidden, target.shape[1:3]))
        if self.seed_velocity is None:
            return (raw, raw.float() - target.float()) if return_error else raw
        velocity = self.seed_velocity(raw, latent, t, noise)
        clean = latent.float() + (1 - t)[:, None, None, None] * velocity
        return (clean, velocity - (target.float() - noise.float())) if return_error else clean

    def sample(self, hidden, grid, *, reference=None, previous=None, spatial_memory=None, spatial_before=None,
               steps=1, temperature=1.0, generator=None):
        if steps < 1:
            raise ValueError("flow steps must be positive")
        spatial_memory = self._reference_memory(reference, spatial_memory)
        context = self.context(hidden, grid, reference, previous=previous, spatial_memory=spatial_memory,
                               spatial_before=spatial_before)
        shape = (len(hidden), *grid, self.channels)
        if temperature:
            latent = torch.randn(shape, device=hidden.device, dtype=context.dtype, generator=generator)
            latent = latent * (self.noise_std * temperature)
        else:
            latent = context.new_zeros(shape)
        initial_noise = latent
        differences = self.frame_differences(hidden, grid)
        for index in range(steps):
            t = context.new_full((len(hidden),), index / steps, dtype=torch.float32)
            clean = self(context, latent, t, spatial_memory=spatial_memory, spatial_before=spatial_before,
                         frame_differences=differences)
            if self.seed_velocity is None:
                latent = clean if index == steps - 1 else torch.lerp(latent, clean, 1 / (steps - index))
            else:
                latent = latent.float() + self.seed_velocity(clean, latent, t, initial_noise) / steps
        return latent


class DetailHeads(nn.Module):
    """A mixture over whole blocks with a context-dependent latent motion variable."""

    def __init__(self, config: Config):
        super().__init__()
        self.components = config.components
        self.rank = config.spatial_rank
        self.channels = config.video_channels
        self.input_motion = config.input_motion
        self.motion_dim = 0 if self.input_motion else config.motion_dim
        self.flow = FlowVisualHead(config) if config.visual_head == "flow" else None
        if self.flow is not None:
            self.regional = None
        elif config.visual_head == "regional":
            self.regional = RegionalVisualHead(config.width, self.channels)
        else:
            self.regional = None
            self.grid = nn.Parameter(torch.zeros(24 * 24, self.channels))
            self.basis = nn.Parameter(torch.randn(self.rank, *self.grid.shape) * 0.015)
            self.coefficients = nn.Linear(config.width, (1 if self.input_motion else self.components) * self.rank)
            if self.input_motion:
                self.grid_residual = GridResidual(config.width, self.channels)
            elif self.motion_dim:
                self.motion_map = nn.Linear(config.width, self.components * self.motion_dim * self.rank)
                nn.init.normal_(self.motion_map.weight, std=0.01)
                nn.init.zeros_(self.motion_map.bias)
            else:
                self.noise_direction = nn.Parameter(torch.randn(*self.grid.shape) * 0.02)
        self.logits = nn.Linear(config.width, self.components)
        self.video_scales = nn.Linear(config.width, 1 if self.input_motion else self.components * 2)
        self.audio = nn.Sequential(
            nn.Linear(config.width, config.head_width), nn.SiLU(),
            nn.Linear(config.head_width, 4 * self.components * config.latent),
        )
        nn.init.constant_(self.video_scales.bias, -2.0)

    def predict_video_mean(self, hidden: Tensor, grid: tuple[int, int]):
        if self.flow is not None:
            return self.flow.sample(hidden, grid, temperature=0)
        if self.regional is not None:
            return self.regional(hidden, grid)
        if math.prod(grid) != self.grid.size(0):
            raise ValueError("choose a supported native-resolution bucket")
        weights = self.coefficients(hidden)
        bias = self.grid.reshape(*grid, self.channels)
        mean = (weights @ self.basis.flatten(1)).reshape(len(hidden), *grid, self.channels) + bias
        return self.grid_residual(mean, hidden)

    def predict_video(self, hidden: Tensor, grid: tuple[int, int], *, detach_scale_input: bool = False):
        mean = self.predict_video_mean(hidden, grid)
        scale_input = hidden.detach() if detach_scale_input else hidden
        scale = F.softplus(self.video_scales(scale_input).float()) + 0.01
        return mean, scale[..., None, None]

    def forward(self, hidden: Tensor, grid: tuple[int, int], *, materialize_mean=True,
                flow_reference=None, flow_previous=None, flow_spatial_memory=None, flow_steps=1,
                flow_temperature=0., generator=None) -> Distribution:
        if self.input_motion:
            if self.flow is None:
                video, diagonal = self.predict_video(hidden, grid)
            else:
                video = self.flow.sample(hidden, grid, reference=flow_reference, steps=flow_steps,
                                         previous=flow_previous, spatial_memory=flow_spatial_memory,
                                         temperature=flow_temperature, generator=generator)
                diagonal = video.new_ones((len(video), 1, 1, 1))
            video = video.unsqueeze(1).expand(-1, self.components, -1, -1, -1)
            audio = self.audio(hidden).reshape(len(hidden), self.components, 2, 2, -1)
            audio_mean, audio_scale = audio.unbind(dim=2)
            return Distribution(self.logits(hidden), video, diagonal.unsqueeze(1),
                                audio_mean, F.softplus(audio_scale) + 0.01, sample_video_noise=False)
        height, width = grid
        if height * width != self.grid.size(0):
            raise ValueError("choose a supported native-resolution bucket")
        weights = self.coefficients(hidden).reshape(len(hidden), -1, self.rank)
        basis = self.basis.flatten(1)
        bias = self.grid.reshape(height, width, self.channels)
        scales = self.video_scales(hidden).float()
        audio = self.audio(hidden).reshape(len(hidden), self.components, 2, 2, -1)
        audio_mean, audio_scale = audio.unbind(dim=2)
        scale_logits = scales.reshape(len(hidden), self.components, 2)
        diagonal = F.softplus(scale_logits[..., 0]) + 0.01
        if self.motion_dim:
            directions = self.motion_map(hidden).reshape(len(hidden), self.components, self.motion_dim, self.rank)
            gate = scale_logits[..., 1].sigmoid().to(directions.dtype)
            motion = BasisMotion(weights, directions * gate[..., None, None], basis, bias)
            video = motion.expand(weights) if materialize_mean else None
            return Distribution(self.logits(hidden), video, diagonal[..., None, None, None],
                                audio_mean, F.softplus(audio_scale) + 0.01, motion=motion)
        video = (weights @ basis).reshape(len(hidden), self.components, height, width, self.channels) + bias
        direction = F.normalize(self.noise_direction.flatten().float(), dim=0).reshape_as(bias)
        shared = F.softplus(scale_logits[..., 1]) + 0.01
        return Distribution(self.logits(hidden), video, diagonal[..., None, None, None], audio_mean,
                            F.softplus(audio_scale) + 0.01, direction, shared * math.sqrt(self.grid.numel()))


class ShiyanVideo(nn.Module):
    def __init__(self, config: Config = Config()):
        super().__init__()
        if config.width % config.heads or config.heads % config.kv_heads or config.width % 32:
            raise ValueError("incompatible width, query heads and KV heads")
        if not 1 <= config.top_k <= config.experts or config.layers < 1:
            raise ValueError("invalid MoE configuration")
        if config.architecture not in {"block_v2", "legacy"}:
            raise ValueError("unknown video architecture")
        if config.visual_head not in {"basis", "regional", "flow"}:
            raise ValueError("unknown visual head")
        if config.visual_head != "basis" and not (config.detail_video and config.input_motion):
            raise ValueError("the spatial visual heads require continuous block prediction")
        if config.visual_head == "flow" and (config.flow_width < 16 or config.flow_width % 16
                                             or config.flow_depth < 1 or config.motion_dim):
            raise ValueError("invalid flow dimensions or duplicate backbone noise")
        if config.adaptive_resolution and config.visual_head != "flow":
            raise ValueError("adaptive resolution requires the flow visual head")
        if (config.flow_previous_grid or config.flow_spatial_attention) and config.visual_head != "flow":
            raise ValueError("external spatial conditions require the flow visual head")
        if (not 0 <= config.flow_cnn_spatial_layer <= config.flow_depth
                or (config.flow_cnn_spatial_layer and not config.flow_spatial_attention)):
            raise ValueError("CNN spatial attention requires spatial history and a valid residual block index")
        if config.position_encoding not in {"learned", "rope"}:
            raise ValueError("unknown position encoding")
        head_dim = config.width // config.heads
        if config.position_encoding == "rope" and head_dim % 2:
            raise ValueError("RoPE requires an even attention head dimension")
        if config.detail_video and (config.global_every < 1 or config.local_window < 1
                                    or config.spatial_rank < 1 or config.components < 1
                                    or not 0 <= config.motion_dim <= config.spatial_rank
                                    or not 4 <= config.video_width <= 1024 or config.video_width % 4):
            raise ValueError("invalid attention or video head configuration")
        self.config = config
        self.words = nn.Embedding(config.vocab_size, config.width)
        self.position = (nn.Embedding(config.max_positions, config.width)
                         if config.position_encoding == "learned" else None)
        self.register_buffer("rotary_indices", torch.arange(0, head_dim, 2), persistent=False)
        self.format_embedding = nn.Embedding(len(BASE_SIZES), config.width)
        if config.adaptive_resolution:
            self.size_projection = nn.Linear(4, config.width, bias=False)
            self.size_classifier = nn.Linear(config.width, len(VIDEO_FORMATS))
            nn.init.zeros_(self.size_projection.weight)
            nn.init.zeros_(self.size_classifier.weight)
            nn.init.zeros_(self.size_classifier.bias)
        self.blocks = BlockEmbedding(config)
        self.input_motion = (InputMotion(config.width, config.motion_dim)
                             if config.detail_video and config.input_motion and config.motion_dim else None)
        if config.detail_video and config.input_motion and config.vocab_size <= max(i for _, i in VIDEO_MARKERS):
            raise ValueError("vocabulary must include Shiyan's video boundary tokens")
        self.layers = nn.ModuleList(
            Layer(config, config.local_window if config.detail_video and i % config.global_every else None)
            for i in range(config.layers)
        )
        self.norm = nn.RMSNorm(config.width)
        self.heads = DetailHeads(config) if config.detail_video else Heads(config)
        self.video = DetailVideoCodec(config) if config.detail_video else VideoCodec(config)
        self.audio = AudioCodec(config)
        self.super_resolution = None if config.detail_video else SuperResolution(config.codec_width)

    def grid_for(self, aspect: str | VideoSpec) -> tuple[int, int]:
        if isinstance(aspect, VideoSpec):
            if not self.config.adaptive_resolution:
                raise ValueError("explicit sizes require an adaptive-resolution checkpoint")
            return aspect.grid
        factor = 8 if self.config.detail_video else 16
        return tuple(size // factor for size in BASE_SIZES[aspect])

    def visual_input(self, frames: Tensor) -> Tensor:
        if self.config.detail_video:
            return frames
        shape = frames.shape
        return F.interpolate(frames.flatten(0, 1), scale_factor=0.5, mode="bilinear",
                             align_corners=False, antialias=True).reshape(*shape[:3], shape[-2] // 2, shape[-1] // 2)

    def prefix(self, text_ids: Tensor, aspect: str):
        index = list(BASE_SIZES).index(aspect)
        condition = self.format_embedding.weight[index].expand(len(text_ids), 1, -1)
        return torch.cat((condition, self.words(text_ids)), dim=1)

    def size_condition(self, specs: Sequence[VideoSpec], like: Tensor):
        features = self.size_projection.weight.new_tensor([spec.features() for spec in specs])
        aspects = torch.tensor([list(BASE_SIZES).index(spec.aspect) for spec in specs],
                               device=features.device)
        orientation = self.format_embedding(aspects) - self.format_embedding.weight[0]
        return (self.size_projection(features) + orientation).to(like.dtype)

    def video_prefix(self, text_ids: Tensor, aspect: str | VideoSpec):
        if self.config.detail_video and self.config.input_motion:
            start = text_ids.new_tensor([token_id for _, token_id in VIDEO_MARKERS[:2]])
            text_ids = torch.cat((text_ids, start.expand(len(text_ids), -1)), dim=1)
        if isinstance(aspect, VideoSpec):
            self.grid_for(aspect)
            prefix = self.prefix(text_ids, "landscape")
            last = prefix[:, -1:] + self.size_condition([aspect], prefix)
            return torch.cat((prefix[:, :-1], last), dim=1)
        return self.prefix(text_ids, aspect)

    def select_video_spec(self, text_ids: Tensor) -> VideoSpec:
        if not self.config.adaptive_resolution:
            raise ValueError("automatic sizing requires an adaptive-resolution checkpoint")
        if len(text_ids) != 1:
            raise ValueError("automatic sizing requires one prompt per stream")
        prefix = self.video_prefix(text_ids, "landscape")[:, :-1]
        hidden, _ = self.backbone(prefix)
        return VIDEO_FORMATS[self.size_classifier(hidden[:, -1]).argmax(dim=-1).item()]

    def video_teacher_states(self, text_ids: Tensor, aspect: str | VideoSpec, targets: Sequence[Block], *,
                             sample_posterior: bool = False, complete_video: Tensor | None = None):
        """Set complete_video for rows that contain the original video endpoint."""
        prefix = self.video_prefix(text_ids, aspect)
        count = len(targets)
        if self.blocks.spatial_pooling:
            embeddings = self.blocks.sequence(targets)
        else:
            embeddings = torch.stack([self.blocks(block) for block in targets], dim=1)
        if isinstance(aspect, VideoSpec):
            embeddings = embeddings + self.size_condition([aspect], embeddings)
        current = torch.cat((prefix[:, -1:], embeddings[:, :-1]), dim=1)
        kl = current.new_zeros(current.shape[:2])
        if self.input_motion is not None and sample_posterior:
            active = torch.stack([block.has_video if block.has_video is not None else
                                  torch.ones_like(block.has_audio) for block in targets], dim=1)
            current, kl = self.input_motion.teacher(current, embeddings, active)
        inputs = torch.cat((prefix[:, :-1], current), dim=1)
        predict_end = complete_video is not None and self.config.detail_video and self.config.input_motion
        if predict_end:
            inputs = torch.cat((inputs, embeddings[:, -1:]), dim=1)
        hidden, _ = self.backbone(inputs)
        states = hidden[:, prefix.size(1) - 1:prefix.size(1) - 1 + count]
        end_loss = states.new_zeros(())
        if predict_end:
            present = torch.stack([block.has_video if block.has_video is not None else
                                   torch.ones_like(block.has_audio) for block in targets], dim=1)
            positions = torch.arange(1, count + 1, device=hidden.device)
            last = (present * positions).amax(dim=1)
            closing_state = hidden[torch.arange(len(hidden), device=hidden.device), prefix.size(1) - 1 + last]
            logits = F.linear(closing_state, self.words.weight)
            ids = text_ids.new_full((len(text_ids),), VIDEO_MARKERS[-1][1])
            weights = (complete_video & (last > 0)).to(logits.dtype)
            end_loss = (F.cross_entropy(logits, ids, reduction="none") * weights).sum() / weights.sum().clamp_min(1)
        return states, kl, end_loss

    def backbone(self, x: Tensor, cache=None):
        offset = 0 if cache is None else cache[0][0].size(2)
        end = offset + x.size(1)
        if end > self.config.max_positions:
            raise ValueError("sequence exceeds the configured position limit")
        rotary = None
        if self.position is not None:
            x = x + self.position.weight[offset:end]
        else:
            positions = torch.arange(offset, end, device=x.device, dtype=torch.float32)
            head_dim = self.config.width // self.config.heads
            inverse = 10_000.0 ** (-self.rotary_indices.float() / head_dim)
            angles = positions[:, None] * inverse
            rotary = angles.cos(), angles.sin()
        updated = []
        for index, layer in enumerate(self.layers):
            x, cache_entry = layer(x, None if cache is None else cache[index], rotary)
            updated.append(cache_entry)
        return self.norm(x), updated

    def text_loss(self, token_ids: Tensor):
        hidden, _ = self.backbone(self.words(token_ids[:, :-1]))
        logits = F.linear(hidden, self.words.weight)
        return F.cross_entropy(logits.flatten(0, 1), token_ids[:, 1:].flatten())

    def encode(self, video: Tensor, audio: Tensor, has_audio: Tensor, state: CodecState, has_video=None,
               *, audio_enabled=True):
        visual, v_state = self.video.encode(video, state.video)
        if audio_enabled:
            sound, a_state = self.audio.encode(audio, state.audio)
        else:
            sound, a_state = audio.new_zeros((len(audio), 2, self.config.latent)), None
            has_audio = torch.zeros_like(has_audio)
        spec = VideoSpec.from_frames(video) if self.config.adaptive_resolution else None
        return Block(visual, sound, has_audio, has_video, spec), CodecState(v_state, a_state)

    def decode(self, block: Block, state: CodecState, high_resolution: bool, *, return_base=False,
               audio_enabled=True):
        decoded, v_state = self.video.decode(block.video, state.video)
        if block.spec is not None:
            decoded = decoded[..., :block.spec.height, :block.spec.width]
        if audio_enabled:
            audio, a_state = self.audio.decode(block.audio, state.audio)
        else:
            audio, a_state = block.audio.new_zeros((len(block.audio), SAMPLES)), None
        sr_state = None
        if self.config.detail_video:
            high = decoded
            if return_base or not high_resolution:
                base = F.avg_pool2d(high.flatten(0, 1), 2).reshape(
                    *high.shape[:3], high.shape[-2] // 2, high.shape[-1] // 2,
                )
        else:
            base = decoded
            high = base
            if high_resolution:
                high, sr_state = self.super_resolution(base, state.super_resolution)
        frames = (base, high) if return_base else (high if high_resolution else base)
        return frames, audio, CodecState(v_state, a_state, sr_state)

    def _decoder_state_from_reference(self, block: Block, high_resolution: bool, audio_enabled: bool) -> CodecState:
        if self.config.detail_video:
            video_state = self.video.decoder_state_from_tail(block.video)
            state = CodecState(video=video_state)
        else:
            # The legacy spatial decoder expands an entire block jointly. The
            # final block covers both two-frame filters' history.
            _, _, state = self.decode(block, CodecState(), high_resolution, audio_enabled=False)
        if audio_enabled:
            state.audio = self.audio.decoder_state_from_tail(block.audio)
        return state

    @torch.inference_mode()
    def generate(self, text_ids: Tensor, aspect: str | VideoSpec | None, count: int, *, high_resolution=False,
                 stochastic=True, reference: Block | Sequence[Block] | None = None, temperature=1.0,
                 reference_images: Sequence[Block] = (), generator: torch.Generator | None = None,
                 audio_enabled=True, flow_steps=1, continue_reference=True):
        """Yield each block immediately as RGB frame tensors and PCM samples."""
        if count < 1:
            raise ValueError("at least one block is required")
        references = (reference,) if isinstance(reference, Block) else (reference or ())
        if reference_images and not self.config.flow_spatial_attention:
            raise ValueError("independent image references require flow reference attention")
        if aspect is None:
            first = next(iter(references or reference_images), None)
            aspect = (first.spec if first is not None else None) or self.select_video_spec(text_ids)
        spec = aspect if isinstance(aspect, VideoSpec) else None
        grid = self.grid_for(aspect)
        if not math.isfinite(temperature) or temperature < 0:
            raise ValueError("temperature must be finite and nonnegative")
        prefix = self.video_prefix(text_ids, aspect)
        size = self.size_condition([spec], prefix) if spec is not None else None
        state = CodecState()
        if reference_images:
            if any(len(block.video) != len(text_ids) for block in reference_images):
                raise ValueError("reference images and video prompt must have the same batch size")
            image_tokens = torch.stack([self.blocks(block) for block in reference_images], dim=1)
            prefix = torch.cat((prefix, image_tokens), dim=1)
        if references:
            if any(len(block.video) != len(text_ids) for block in references):
                raise ValueError("reference and target must use the same batch size")
            if continue_reference:
                for block in references:
                    if block.video.shape[1:3] != grid or (spec is not None and block.spec not in (None, spec)):
                        raise ValueError("continuation and reference must use the same video size")
                state = self._decoder_state_from_reference(references[-1], high_resolution, audio_enabled)
            condition = torch.stack([self.blocks(block) for block in references], dim=1)
            if size is not None:
                condition = condition + size
            prefix = torch.cat((prefix, condition), dim=1)
        if self.input_motion is not None and stochastic and temperature:
            current = self.input_motion.infer(prefix[:, -1:], temperature, generator)
            prefix = torch.cat((prefix[:, :-1], current), dim=1)
        hidden, cache = self.backbone(prefix)
        flow = self.config.visual_head == "flow"
        spatial_buffer = None
        if self.config.flow_spatial_attention:
            if prefix.size(1) + count - 1 > self.config.max_positions:
                raise ValueError("sequence exceeds the configured position limit")
            attention = self.heads.flow.condition.spatial_attention
            image_cells = sum(image.video.size(1) * image.video.size(2) for image in reference_images)
            video_cells = sum(block.video.size(1) * block.video.size(2) for block in references)
            spatial_buffer = SpatialMemoryBuffer(image_cells + video_cells + (count - 1) * math.prod(grid))
            if reference_images:
                spatial_buffer.append(attention.prepare(tuple(block.video for block in reference_images)))
            if references:
                spatial_buffer.append(attention.prepare(tuple(block.video for block in references), video_start=0))
        previous = references[-1].video if references and continue_reference else None
        first_image = references[0].video if references and references[0].video.shape[1:3] == grid else None
        for index in range(count):
            options = {"materialize_mean": False} if self.config.detail_video and self.config.motion_dim else {}
            if flow:
                options.update(flow_reference=first_image, flow_previous=previous,
                               flow_spatial_memory=spatial_buffer.view() if spatial_buffer is not None else None,
                               flow_steps=flow_steps,
                               flow_temperature=temperature if stochastic else 0., generator=generator)
            block = self.heads(hidden[:, -1], grid, **options).sample(
                stochastic, temperature=temperature, generator=generator, audio_enabled=audio_enabled,
            )
            block.spec = spec
            previous = block.video
            video, audio, state = self.decode(block, state, high_resolution or spec is not None,
                                              audio_enabled=audio_enabled)
            yield video.clamp(0, 1), audio
            if index + 1 < count:
                if spatial_buffer is not None:
                    spatial_buffer.append(attention.prepare((block.video,), video_start=len(references) + index))
                current = self.blocks(block).unsqueeze(1)
                if size is not None:
                    current = current + size
                if self.input_motion is not None and stochastic:
                    current = self.input_motion.infer(current, temperature, generator)
                hidden, cache = self.backbone(current, cache)
