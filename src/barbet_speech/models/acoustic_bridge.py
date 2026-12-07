"""Differentiable expansion of continuous Barbet unit states by integer plan."""
import torch
from torch import nn


class AcousticBridge(nn.Module):
    def __init__(self, hidden_size=1536, width=32):
        super().__init__()
        self.hidden_size = hidden_size
        self.projection = nn.Sequential(nn.LayerNorm(hidden_size), nn.Linear(hidden_size, width), nn.SiLU(), nn.Linear(width, width))

    def forward(self, states, unit_indices, mask=None):
        if states.ndim != 3 or states.shape[-1] != self.hidden_size or unit_indices.ndim != 2 or states.shape[0] != unit_indices.shape[0]:
            raise ValueError('expected states [B,L,1536] and integer plan [B,T]')
        if unit_indices.dtype != torch.long or (unit_indices < 0).any() or (unit_indices >= states.shape[1]).any():
            raise ValueError('unit indices outside Barbet sequence')
        units = self.projection(states)
        frames = units.gather(1, unit_indices[..., None].expand(-1, -1, units.shape[-1]))
        return frames if mask is None else frames * mask[..., None]
