"""Conditional multiscale velocity model with finite O(T) acoustic context."""
from __future__ import annotations
from dataclasses import dataclass, replace
import math
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
from torch.nn import functional as F
from .layers import SequenceBlock


@dataclass(frozen=True)
class FlowConditions:
    hard: torch.Tensor
    context: torch.Tensor | None = None
    identity: torch.Tensor | None = None
    history: torch.Tensor | None = None
    history_mask: torch.Tensor | None = None
    known: torch.Tensor | None = None
    known_mask: torch.Tensor | None = None

    def drop_soft(self):
        """CFG policy preserves phonology, timing, identity and known-region constraints."""
        return replace(self, context=None)

    def slice(self, start, stop):
        return replace(self, hard=self.hard[:, start:stop],
                       context=None if self.context is None else self.context[:, start:stop],
                       known=None if self.known is None else self.known[:, start:stop],
                       known_mask=None if self.known_mask is None else self.known_mask[:, start:stop])


class AcousticFlow(nn.Module):
    def __init__(self, latent_dim=128, width=32, depth=2, condition_dim=32, identity_dim=32,
                 history_frames=32, history_injection='late', activation_checkpointing=False):
        super().__init__()
        if history_injection not in ('early', 'late', 'off'):
            raise ValueError('history_injection must be early, late or off')
        self.latent_dim, self.condition_dim, self.identity_dim = latent_dim, condition_dim, identity_dim
        self.activation_checkpointing = activation_checkpointing
        self.history_frames, self.history_injection = history_frames, history_injection
        self.input = nn.Linear(latent_dim, width)
        self.hard = nn.Linear(condition_dim, width)
        self.context = nn.Linear(condition_dim, width, bias=False)
        self.identity = nn.Linear(identity_dim, width, bias=False)
        self.history = nn.Linear(latent_dim, width, bias=False)
        self.known = nn.Linear(latent_dim, width, bias=False)
        self.time = nn.Sequential(nn.Linear(32, width), nn.SiLU(), nn.Linear(width, width))
        self.fine = nn.ModuleList(SequenceBlock(width, 1 + i % 3) for i in range(depth))
        self.coarse = nn.ModuleList(SequenceBlock(width, 1 + i % 3) for i in range(depth))
        self.refine = nn.ModuleList(SequenceBlock(width, 1 + i % 3) for i in range(depth))
        self.down = nn.Linear(2 * width, width)
        self.up = nn.Linear(width, 2 * width)
        self.output = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, latent_dim))
        # Pairing uses at most the next 50Hz frame; all sequence blocks are causal.
        self.lookahead_frames = 1
        self.receptive_field_frames = 2 + sum(b.left_context for b in self.fine) + 2 * sum(b.left_context for b in self.coarse) + sum(b.left_context for b in self.refine)
        self.maximum_attention_elements = 0  # convolutional alternative; no NxN allocation

    def _history(self, conditions, b, dtype, device):
        if conditions.history is None or self.history_injection == 'off':
            return None
        history = conditions.history[:, -self.history_frames:]
        if history.shape[0] != b or history.shape[-1] != self.latent_dim:
            raise ValueError('history belongs to a different batch/latent contract')
        mask = torch.ones(history.shape[:2], device=device, dtype=dtype) if conditions.history_mask is None else conditions.history_mask[:, -self.history_frames:].to(dtype)
        # A separate bounded continuation channel. No mutable model-level history.
        return self.history((history * mask[..., None]).sum(1) / mask.sum(1, keepdim=True).clamp_min(1))[:, None]

    def forward(self, z, t, conditions: FlowConditions, valid_mask=None):
        b, frames, d = z.shape
        if d != self.latent_dim or frames == 0 or conditions.hard.shape != (b, frames, self.condition_dim):
            raise ValueError('latent and hard condition contracts do not match')
        valid_mask = torch.ones((b, frames), device=z.device, dtype=torch.bool) if valid_mask is None else valid_mask
        if valid_mask.shape != z.shape[:2]:
            raise ValueError('valid mask must use latent frames')
        t = torch.as_tensor(t, device=z.device, dtype=z.dtype).expand(b).reshape(b, 1)
        frequencies = torch.exp(torch.arange(16, device=z.device, dtype=z.dtype) * (-math.log(10000) / 15))
        phase = t * frequencies[None] * 1000
        time = self.time(torch.cat([phase.sin(), phase.cos()], dim=-1))[:, None]
        h = self.input(z * valid_mask[..., None]) + self.hard(conditions.hard * valid_mask[..., None]) + time
        if conditions.context is not None:
            if conditions.context.shape != conditions.hard.shape:
                raise ValueError('soft context length mismatch')
            h = h + self.context(conditions.context * valid_mask[..., None])
        if conditions.identity is not None:
            if conditions.identity.shape != (b, self.identity_dim):
                raise ValueError('identity shape mismatch')
            h = h + self.identity(conditions.identity)[:, None]
        if conditions.known is not None:
            if conditions.known_mask is None or conditions.known.shape != z.shape or conditions.known_mask.shape != z.shape[:2]:
                raise ValueError('known latent needs its independent region mask')
            h = h + self.known(conditions.known * conditions.known_mask[..., None])
        hist = self._history(conditions, b, z.dtype, z.device)
        if hist is not None and self.history_injection == 'early':
            h = h + hist
        h = h * valid_mask[..., None]
        for block in self.fine:
            h = checkpoint(block, h, valid_mask, use_reentrant=False) if self.activation_checkpointing and self.training and torch.is_grad_enabled() else block(h, valid_mask)
        skip = h
        paired = F.pad(h, (0, 0, 0, frames % 2))
        paired_mask = F.pad(valid_mask, (0, frames % 2), value=False).reshape(b, -1, 2).any(-1)
        coarse = self.down(paired.reshape(b, -1, 2 * h.shape[-1])) * paired_mask[..., None]
        for block in self.coarse:
            coarse = checkpoint(block, coarse, paired_mask, use_reentrant=False) if self.activation_checkpointing and self.training and torch.is_grad_enabled() else block(coarse, paired_mask)
        h = skip + self.up(coarse).reshape(b, -1, h.shape[-1])[:, :frames]
        if hist is not None and self.history_injection == 'late':
            h = h + hist
        for block in self.refine:
            h = checkpoint(block, h, valid_mask, use_reentrant=False) if self.activation_checkpointing and self.training and torch.is_grad_enabled() else block(h, valid_mask)
        return self.output(h) * valid_mask[..., None]

    def forward_chunked(self, z, t, conditions, valid_mask=None, chunk_frames=64):
        """Exact bounded-window evaluation of this finite-context vector field.

        Pairing alignment is kept at even global frame indices. Each local call
        includes declared left context and one right frame, independent of T.
        """
        if chunk_frames < 2:
            raise ValueError('chunk_frames must be at least 2')
        outputs = []
        for begin in range(0, z.shape[1], chunk_frames):
            end = min(begin + chunk_frames, z.shape[1])
            left = max(0, begin - self.receptive_field_frames)
            left -= left % 2
            right = min(z.shape[1], end + 2)
            local_mask = None if valid_mask is None else valid_mask[:, left:right]
            result = self(z[:, left:right], t, conditions.slice(left, right), local_mask)
            outputs.append(result[:, begin - left:end - left])
        return torch.cat(outputs, dim=1)
