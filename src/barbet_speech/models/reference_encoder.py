"""Trainable reference conditioner; downstream enrollment freezes its identity result."""
import torch
from torch import nn
from .layers import CausalConv1d, SequenceBlock, sequence_mask


class ReferenceEncoder(nn.Module):
    def __init__(self, width=32, identity_dim=32, depth=2):
        super().__init__()
        self.front = nn.Sequential(CausalConv1d(1, width, 31, stride=16), nn.SiLU(),
                                   CausalConv1d(width, width, 15, stride=15))
        self.blocks = nn.ModuleList(SequenceBlock(width, 1 + i % 3) for i in range(depth))
        self.output = nn.Linear(width * 2, identity_dim)

    def forward(self, waveform, lengths=None):
        lengths = torch.full((waveform.shape[0],), waveform.shape[-1], device=waveform.device, dtype=torch.long) if lengths is None else lengths
        waveform = waveform * sequence_mask(lengths, waveform.shape[-1])[:, None]
        h = self.front(waveform).transpose(1, 2)
        mask = sequence_mask((lengths + 239) // 240, h.shape[1])
        for block in self.blocks:
            h = block(h, mask)
        denom = mask.sum(1, keepdim=True).clamp_min(1)
        mean = (h * mask[..., None]).sum(1) / denom
        variance = ((h - mean[:, None]).square() * mask[..., None]).sum(1) / denom
        identity = self.output(torch.cat([mean, variance.clamp_min(1e-5).sqrt()], -1))
        return torch.nn.functional.normalize(identity, dim=-1)
