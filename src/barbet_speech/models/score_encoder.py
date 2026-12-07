"""Typed phonological content and scalar time-control encoding."""
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
from .layers import SequenceBlock


class ScoreEncoder(nn.Module):
    def __init__(self, phone_vocab=256, width=32, depth=2, language_vocab=4, tone_vocab=11, stress_vocab=4, scalar_dim=8, activation_checkpointing=False):
        super().__init__()
        self.width, self.scalar_dim = width, scalar_dim
        self.activation_checkpointing = activation_checkpointing
        self.phone = nn.Embedding(phone_vocab, width)
        self.language = nn.Embedding(language_vocab, width)
        self.tone = nn.Embedding(tone_vocab, width)
        self.stress = nn.Embedding(stress_vocab, width)
        # phase, elapsed, remaining, boundary, pressure+, pressure-, and validity flags
        self.scalars = nn.Linear(scalar_dim, width)
        self.blocks = nn.ModuleList(SequenceBlock(width, 1 + i % 3) for i in range(depth))
        self.receptive_field_frames = 1 + sum(b.left_context for b in self.blocks)

    def forward(self, phones, languages=None, tones=None, stress=None, scalars=None, mask=None):
        if phones.ndim != 2:
            raise ValueError('phones must be [B,T100]')
        defaults = torch.zeros_like(phones)
        languages = defaults if languages is None else languages
        tones = defaults if tones is None else tones
        stress = defaults if stress is None else stress
        x = self.phone(phones) + self.language(languages) + self.tone(tones) + self.stress(stress)
        if scalars is not None:
            if scalars.shape != (*phones.shape, self.scalar_dim) or not torch.isfinite(scalars).all():
                raise ValueError('controls must have finite scalar features and exact T100 shape')
            x = x + self.scalars(scalars)
        if mask is not None:
            x = x * mask[..., None]
        for block in self.blocks:
            x = checkpoint(block, x, mask, use_reentrant=False) if self.activation_checkpointing and self.training and torch.is_grad_enabled() else block(x, mask)
        return x
