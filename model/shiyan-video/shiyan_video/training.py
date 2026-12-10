"""Self-supervised objectives for codec pretraining and next-block prediction."""

from collections.abc import Callable
from math import log, pi

import torch
from torch import Tensor
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .model import BASE_SIZES, FRAMES, SAMPLES, BasisMotion, Block, CodecState, ShiyanVideo


def masked_mean(values: Tensor, mask: Tensor) -> Tensor:
    weighted = mask.expand_as(values)
    return (values * weighted).sum() / weighted.sum().clamp_min(1)


def image_loss(prediction: Tensor, target: Tensor, valid: Tensor, features: Callable | None) -> Tensor:
    pixels = masked_mean((prediction - target).abs(), valid[..., None, None, None])
    if features is None:
        return pixels
    flat = prediction.flatten(0, 1)
    desired = target.flatten(0, 1)
    actual_features = features(flat)
    with torch.no_grad():
        desired_features = features(desired)
    feature_mask = valid.flatten().reshape(-1, *([1] * (actual_features.ndim - 1)))
    return pixels + 0.1 * masked_mean((actual_features - desired_features).abs(), feature_mask)


def spectral_loss(prediction: Tensor, target: Tensor, valid: Tensor) -> Tensor:
    loss = prediction.new_zeros(())
    prediction = (prediction * valid).float()
    target = (target * valid).float()
    for size in (256, 512, 1024):
        window = torch.hann_window(size, device=prediction.device)

        def spectrum(samples):
            return torch.stft(samples, size, size // 4, window=window, return_complex=True).abs().log1p()

        distance = (spectrum(prediction) - spectrum(target)).abs().mean(dim=(1, 2))
        loss = loss + masked_mean(distance, valid.any(dim=1))
    return loss / 3


def diagonal_log_prob(value: Tensor, mean: Tensor, scale: Tensor) -> Tensor:
    delta = (value[:, None].float() - mean.float()) / scale.float()
    return (-0.5 * delta.square() - scale.float().log() - 0.5 * log(2 * pi)).flatten(2).sum(2)


def rank_one_log_prob(value: Tensor, mean: Tensor, diagonal: Tensor, direction: Tensor, shared: Tensor):
    """Exact log probability for covariance diagonal² I + shared² vvᵀ, with unit v."""
    with torch.autocast(device_type=value.device.type, enabled=False):
        delta = (value[:, None].float() - mean.float()).flatten(2)
        parallel = delta @ direction.flatten().float()
        perpendicular = (delta.square().sum(-1) - parallel.square()).clamp_min(0)
        variance = diagonal.flatten(2).squeeze(-1).float().square()
        parallel_variance = variance + shared.float().square()
        dimension = delta.size(-1)
        log_det = (dimension - 1) * variance.log() + parallel_variance.log()
        return -0.5 * (perpendicular / variance + parallel.square() / parallel_variance
                       + log_det + dimension * log(2 * pi))


def motion_log_prob(value: Tensor, mean: Tensor, diagonal: Tensor, motion: BasisMotion) -> Tensor:
    """Marginalize the early Gaussian variable in coefficient space."""
    with torch.autocast(device_type=value.device.type, enabled=False):
        delta = (value[:, None].float() - mean.float()).flatten(2)
        basis, transform = motion.basis.float(), motion.noise_map.float()
        variance = diagonal.flatten(2).squeeze(-1).float().square()
        # Woodbury and the determinant lemma reduce the solve to motion_dim².
        gram = basis @ basis.T
        gram = transform @ gram @ transform.transpose(-1, -2)
        matrix = torch.eye(transform.size(-2), dtype=gram.dtype, device=gram.device)
        matrix = matrix + gram / variance[..., None, None]
        factor = torch.linalg.cholesky(matrix)
        signal = transform @ (delta @ basis.T).unsqueeze(-1)
        whitened = torch.linalg.solve_triangular(factor, signal / variance[..., None, None], upper=False)
        distance = (delta.square().sum(-1) / variance - whitened.square().sum((-1, -2))).clamp_min(0)
        dimensions = delta.size(-1)
        log_det = dimensions * variance.log() + 2 * factor.diagonal(dim1=-2, dim2=-1).log().sum(-1)
        return -0.5 * (distance + log_det + dimensions * log(2 * pi))


def block_likelihood(distribution, target: Block, valid: Tensor):
    if distribution.motion is not None:
        video = motion_log_prob(target.video, distribution.video_mean, distribution.video_scale,
                                distribution.motion)
    elif distribution.video_direction is not None:
        video = rank_one_log_prob(target.video, distribution.video_mean, distribution.video_scale,
                                  distribution.video_direction, distribution.video_shared_scale)
    else:
        video = diagonal_log_prob(target.video, distribution.video_mean, distribution.video_scale)
    audio = diagonal_log_prob(target.audio, distribution.audio_mean, distribution.audio_scale)
    mixture = distribution.logits.float().log_softmax(-1)
    joint = mixture + video * target.has_video[:, None] + audio * target.has_audio[:, None]
    dimensions = (target.video[0].numel() * target.has_video
                  + target.audio[0].numel() * target.has_audio)
    likelihood = masked_mean(-joint.logsumexp(-1) / dimensions.clamp_min(1), valid)
    selected = joint.detach().argmax(-1)
    if distribution.motion is not None or distribution.video_direction is not None:
        # The exact joint density already trains the gate, but dividing by all latent
        # dimensions makes that gradient tiny. Also supervise the selected component.
        likelihood = likelihood + 0.02 * masked_mean(-mixture.gather(1, selected[:, None]).squeeze(1), valid)
        audio_only = -(mixture + audio).logsumexp(-1) / target.audio[0].numel()
        likelihood = likelihood + 0.25 * masked_mean(audio_only, valid & target.has_audio & target.has_video)
    rows = torch.arange(len(selected), device=selected.device)
    decoded = Block(distribution.video_mean[rows, selected], distribution.audio_mean[rows, selected],
                    target.has_audio)
    return likelihood, decoded


def av_losses(model: ShiyanVideo, text_ids: Tensor, aspect: str, frames: Tensor, audio: Tensor,
              valid_frames: Tensor, valid_samples: Tensor, *, stage: str,
              features: Callable | None = None, video_only: bool = False,
              complete_video: Tensor | None = None):
    """Train on fixed-length buckets. Masks identify real frames and audio samples."""
    if stage not in {"codec", "generator", "joint"}:
        raise ValueError("stage must be codec, generator or joint")
    batch, total_frames, _, height, width = frames.shape
    if (height, width) != tuple(size * 2 for size in BASE_SIZES[aspect]):
        raise ValueError("ground truth must use the chosen high-resolution bucket")
    if not total_frames or total_frames % FRAMES or audio.shape[1] != total_frames // FRAMES * SAMPLES:
        raise ValueError("training data must consist of complete padded blocks")
    visual_input = model.visual_input(frames)
    low = (F.avg_pool2d(frames.flatten(0, 1), 2).reshape(batch, total_frames, 3, height // 2, width // 2)
           if model.config.detail_video else visual_input)
    encoder_state = CodecState()
    targets = []
    with torch.set_grad_enabled(torch.is_grad_enabled() and stage == "codec"):
        for frame_start in range(0, total_frames, FRAMES):
            sample_start = frame_start // FRAMES * SAMPLES
            sample_slice = slice(sample_start, sample_start + SAMPLES)
            target, encoder_state = model.encode(
                visual_input[:, frame_start:frame_start + FRAMES], audio[:, sample_slice],
                valid_samples[:, sample_slice].any(1), encoder_state,
                has_video=valid_frames[:, frame_start:frame_start + FRAMES].any(1),
                audio_enabled=not video_only,
            )
            targets.append(target)

    likelihood = frames.new_zeros(())
    video_kl = frames.new_zeros(())
    video_end = frames.new_zeros(())
    predicted = targets
    if stage != "codec":
        hidden, block_kl, video_end = model.video_teacher_states(
            text_ids, aspect, targets, sample_posterior=model.training, complete_video=complete_video,
        )
        video_present = torch.stack([block.has_video for block in targets], dim=1)
        video_kl = masked_mean(block_kl, video_present)
        predicted, block_losses = [], []

        def fit_block(state, target, observed):
            distribution = model.heads(state, target.video.shape[1:3])
            loss, decoded = block_likelihood(distribution, target, observed)
            return loss, decoded.video, decoded.audio

        for index, target in enumerate(targets):
            state = hidden[:, index]
            observed = valid_frames[:, index * FRAMES:(index + 1) * FRAMES].any(1)
            observed = observed | target.has_audio
            if model.config.detail_video and torch.is_grad_enabled():
                loss, video, sound = checkpoint(fit_block, state, target, observed, use_reentrant=False)
            else:
                loss, video, sound = fit_block(state, target, observed)
            block_losses.append(loss)
            if stage == "joint":
                predicted.append(Block(video, sound, target.has_audio))
        likelihood = torch.stack(block_losses).mean()
        if stage == "generator":
            total = likelihood + 0.01 * video_kl + video_end
            return {"total": total, "latent": likelihood, "video_kl": video_kl, "video_end": video_end}

    decoder_state = CodecState()
    bases, highs, sounds = [], [], []
    for block in predicted:
        (base, high), sound, decoder_state = model.decode(block, decoder_state, True, return_base=True,
                                                          audio_enabled=not video_only)
        bases.append(base)
        highs.append(high)
        sounds.append(sound)
    base, high, sound = (torch.cat(parts, dim=1) for parts in (bases, highs, sounds))
    low_loss = image_loss(base, low, valid_frames, None)
    high_loss = image_loss(high, frames, valid_frames, features)
    temporal = image_loss(high.diff(dim=1), frames.diff(dim=1),
                          valid_frames[:, 1:] & valid_frames[:, :-1], None)
    waveform = sound.new_zeros(()) if video_only else masked_mean((sound - audio).abs(), valid_samples)
    spectral = sound.new_zeros(()) if video_only else spectral_loss(sound, audio, valid_samples)
    total = likelihood + 0.01 * video_kl + video_end + low_loss + high_loss + 0.25 * temporal + waveform + 0.1 * spectral
    return {"total": total, "latent": likelihood, "base": low_loss, "high": high_loss,
            "temporal": temporal, "waveform": waveform, "stft": spectral, "video_kl": video_kl,
            "video_end": video_end}
