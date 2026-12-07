"""Order-preserving 100Hz→50Hz control folding with independent cell masks."""
import torch
from torch import nn
from torch.nn import functional as F


class MicroTimingEncoder(nn.Module):
    def __init__(self, input_dim=32, output_dim=32):
        super().__init__()
        self.project = nn.Sequential(nn.Linear(input_dim * 2 + 2, output_dim), nn.SiLU(), nn.Linear(output_dim, output_dim))

    def forward(self, controls, mask=None):
        if controls.ndim != 3:
            raise ValueError('controls must be [B,T100,D]')
        mask = torch.ones(controls.shape[:2], dtype=torch.bool, device=controls.device) if mask is None else mask
        if mask.shape != controls.shape[:2]:
            raise ValueError('control mask is not a latent mask')
        x = controls * mask[..., None]
        if x.shape[1] % 2:
            x, mask = F.pad(x, (0, 0, 0, 1)), F.pad(mask, (0, 1), value=False)
        b, t, d = x.shape
        pairs = x.reshape(b, t // 2, 2 * d)
        cell_mask = mask.reshape(b, t // 2, 2)
        return self.project(torch.cat([pairs, cell_mask.to(x)], -1)) * cell_mask.any(-1)[..., None]
