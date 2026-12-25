"""Logit-normal rectified-flow training for the content + GE2E decoder."""

import torch
from torch.nn import functional as F


def make_decoder():
    """Requires the V2SFlow decoder and its runtime dependencies."""
    from v2sflow.models.decoder import V2SFlowDecoder_S_2

    return V2SFlowDecoder_S_2(
        content_vocab_size=5000,
        speaker_embed_dim=256,
        pitch_vocab_size=None,
        enable_flash_attn=False,
        enable_layernorm_kernel=False,
    )


def training_loss(model, clean, valid, content, content_valid, speaker, *, noise=None, t=None):
    """clean: stacked mel frames [B,T,160]; masks: True for real frames, not padding."""
    if clean.ndim != 3 or clean.shape[:2] != valid.shape or valid.dtype != torch.bool:
        raise ValueError("Expected [B,frames,channels] and boolean [B,frames]")
    if not valid.any(dim=1).all():
        raise ValueError("No valid frames")
    if content.shape != content_valid.shape or content_valid.dtype != torch.bool:
        raise ValueError("Content IDs and validity mask must have matching shapes")
    if t is None:
        dist = torch.distributions.LogisticNormal(torch.zeros(1), torch.ones(1))
        t = dist.sample((clean.shape[0],))[:, 0].to(clean.device) * 1000
    if noise is None:
        noise = torch.randn_like(clean)
    if noise.shape != clean.shape or t.shape != (clean.size(0),):
        raise ValueError("Noise must match mel tensor and time must be [B]")
    if not torch.isfinite(t).all() or (t < 0).any() or (t > 1000).any():
        raise ValueError("Expected diffusion time in [0,1000]")

    fraction = 1 - t.float()[:, None, None] / 1000
    mixed = (1 - fraction) * noise + fraction * clean
    result = model(
        mixed,
        t,
        x_mask_for_padding=valid,
        content=content.int(),
        content_mask_for_padding=content_valid,
        speaker=speaker,
    )
    pred = result["prediction"] if isinstance(result, dict) else result
    if pred.shape != clean.shape:
        raise ValueError("Expected a clean mel estimate for every frame")
    mask = valid.unsqueeze(-1)
    loss = F.l1_loss((pred - noise) * mask, (clean - noise) * mask, reduction="sum")
    return loss / (mask.sum() * clean.size(-1))
