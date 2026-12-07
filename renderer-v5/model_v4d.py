"""v4d flow = v4c + a known acoustic prefix (continuation).  The base AcousticFlow already has a `known` input (clean latent
of frames that are given, added to the input) which the v2..v4c renderers refused; FlowV4d accepts it.  With known=None it is
exactly FlowV2, so every earlier checkpoint runs unchanged."""
import math
import sys
from pathlib import Path

import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'renderer-v2'))
from model_v2 import FlowV2  # noqa: E402


class FlowV4d(FlowV2):
    def forward(self, z, t, conditions, valid_mask=None):
        b, frames, d = z.shape
        if d != self.latent_dim or frames == 0 or conditions.hard.shape != (b, frames, self.condition_dim):
            raise ValueError('latent and hard condition contracts do not match')
        valid_mask = torch.ones((b, frames), device=z.device, dtype=torch.bool) if valid_mask is None else valid_mask
        t = torch.as_tensor(t, device=z.device, dtype=z.dtype).expand(b).reshape(b, 1)
        frequencies = torch.exp(torch.arange(16, device=z.device, dtype=z.dtype) * (-math.log(10000) / 15))
        phase = t * frequencies[None] * 1000
        time = self.time(torch.cat([phase.sin(), phase.cos()], dim=-1))[:, None]
        h = self.input(z * valid_mask[..., None]) + self.hard(conditions.hard * valid_mask[..., None]) + time
        if conditions.context is not None:
            h = h + self.context(conditions.context * valid_mask[..., None])
        if conditions.known is not None:
            h = h + self.known((conditions.known * conditions.known_mask[..., None]).to(h.dtype))
        if conditions.history is not None or conditions.identity is not None:
            raise ValueError('v4d renderer does not use history/identity inputs')
        g = self.global_condition(conditions, b, h.dtype)
        inject = iter(self.cond_blocks)
        h = h * valid_mask[..., None]
        for block in self.fine:
            h = block(h + next(inject)(g)[:, None], valid_mask)
        skip = h
        paired = F.pad(h, (0, 0, 0, frames % 2))
        paired_mask = F.pad(valid_mask, (0, frames % 2), value=False).reshape(b, -1, 2).any(-1)
        coarse = self.down(paired.reshape(b, -1, 2 * h.shape[-1])) * paired_mask[..., None]
        for block in self.coarse:
            coarse = block(coarse + next(inject)(g)[:, None], paired_mask)
        h = skip + self.up(coarse).reshape(b, -1, h.shape[-1])[:, :frames]
        for block in self.refine:
            h = block(h + next(inject)(g)[:, None], valid_mask)
        return self.output(h) * valid_mask[..., None]


def enable_known(system, trainable=False, zero=False):
    """switch the flow of a build_system_v4 system to FlowV4d; zero=True for the warm start (the layer was never trained)"""
    if not isinstance(system.flow, FlowV4d):               # a subclass (model_v6.FlowV6f: recording-condition input) stays what it is
        system.flow.__class__ = FlowV4d
    if zero:
        with torch.no_grad():
            system.flow.known.weight.zero_()
    system.flow.known.weight.requires_grad_(trainable)
    return system
