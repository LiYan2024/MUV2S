"""MUV2S video encoder. External mAV-HuBERT and Conformer code is not vendored."""

import torch
from torch import nn
from torch.nn import functional as F


def make_conformer():
    """Requires the V2SFlow ESPnet fork with forward_after_frontend, not vanilla ESPnet."""
    from espnet.nets.pytorch_backend.transformer.encoder import Encoder

    return Encoder(
        idim=-1,
        attention_dim=512,
        attention_heads=8,
        linear_units=2048,
        num_blocks=12,
        dropout_rate=0.1,
        positional_dropout_rate=0.1,
        attention_dropout_rate=0.1,
        input_layer="conv3d",
        normalize_before=True,
        macaron_style=1,
        encoder_attn_layer_type="rel_mha",
        use_cnn_module=1,
        zero_triu=False,
        cnn_module_kernel=31,
        relu_type="swish",
        a_upsample_ratio=1,
    )


def linear(in_features, out_features):
    layer = nn.Linear(in_features, out_features)
    nn.init.xavier_uniform_(layer.weight)
    nn.init.zeros_(layer.bias)
    return layer


class ContentHead(nn.Module):
    def __init__(self, classes, dropout):
        super().__init__()
        layers = []
        for _ in range(2):
            layers.extend([nn.Linear(512, 512), nn.GELU()])
            if dropout:
                layers.append(nn.Dropout(dropout))
        self.projection = nn.Sequential(*layers)
        self.last_layer = nn.Linear(512, classes)
        for layer in self.modules():
            if isinstance(layer, nn.Linear):
                nn.init.kaiming_normal_(layer.weight, mode="fan_out")

    def forward(self, x):
        return self.last_layer(self.projection(x))


class Encoder(nn.Module):
    """Accepts a Fairseq-style visual wrapper; can also consume precomputed features."""

    def __init__(
        self,
        backbone,
        *,
        final_dropout,
        conformer_factory=make_conformer,
        vocab_size=5000,
        offset=4,
    ):
        super().__init__()
        self.backbone = backbone
        self.content_in = linear(1024, 512)
        self.speaker_in = linear(1024, 512)
        self.content = conformer_factory()
        self.speaker = conformer_factory()
        if self.content is self.speaker:
            raise ValueError("Content and speaker must have independent Conformers")
        self.final_dropout = nn.Dropout(final_dropout)
        self.content_head = ContentHead(vocab_size + offset, final_dropout)
        self.speaker_projection = linear(512, 256)
        self.speaker_head = linear(256, 256)

    def forward(self, **net_input):
        output = self.backbone(**net_input)
        return self.from_features(
            output["encoder_out"].transpose(0, 1), output["encoder_padding_mask"]
        )

    def from_features(self, video, padding):
        if video.ndim != 3 or video.size(-1) != 1024 or padding.shape != video.shape[:2]:
            raise ValueError("Expected [batch,time,1024] visual features and matching padding")
        if padding.dtype != torch.bool or padding.all(dim=1).any():
            raise ValueError("Need a boolean padding mask and at least one frame per clip")
        valid = (~padding).unsqueeze(1)
        c = self.content_in(video).repeat_interleave(2, dim=1)
        c, c_valid = self.content.forward_after_frontend(c, masks=valid.repeat_interleave(2, dim=2))
        logits = self.content_head(self.final_dropout(c))
        s, s_valid = self.speaker.forward_after_frontend(self.speaker_in(video), masks=valid)
        s = self.speaker_projection(s)
        valid_frames = s_valid.transpose(1, 2)
        pooled = s.masked_fill(~valid_frames, 0).sum(1) / valid_frames.sum(1).to(s.dtype)
        speaker = F.normalize(F.relu(self.speaker_head(pooled)).float(), dim=1, eps=1e-5)
        return logits, c_valid.squeeze(1), speaker


def encoder_loss(outputs, raw_units, target_speaker, *, offset=4):
    """Raw IDs are 0..K-1; -1 indicates padding. Reduce summed losses per sentence."""
    logits, valid, speaker = outputs
    if (
        raw_units.ndim != 2
        or raw_units.size(0) != logits.size(0)
        or speaker.shape != target_speaker.shape
    ):
        raise ValueError("Batch or target shape mismatch")
    n = min(logits.size(1), raw_units.size(1))
    ids = raw_units[:, :n].long()
    if (ids < -1).any() or (ids >= logits.size(-1) - offset).any():
        raise ValueError("Expected raw codebook IDs, not offset Fairseq IDs")
    use = valid[:, :n] & (ids >= 0)
    if not use.any(dim=1).all():
        raise ValueError("Every clip needs a valid content token")
    ce = F.cross_entropy(
        logits[:, :n][use], ids[use] + offset, reduction="sum", label_smoothing=0.1
    )
    cosine = F.cosine_similarity(speaker, F.normalize(target_speaker.float(), dim=1, eps=1e-5))
    spk = (1 - cosine).sum()
    return (ce + 50.0 * spk) / logits.size(0)
