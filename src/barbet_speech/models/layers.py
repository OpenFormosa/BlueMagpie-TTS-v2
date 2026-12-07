"""Finite receptive field building blocks, independently implemented in PyTorch.

SnakeBeta equation and alias-filtered periodic activations are based on the
BigVGAN design (NVIDIA, MIT). No pretrained weights or copied implementation.
"""
from __future__ import annotations
import math
import torch
from torch import nn
from torch.nn import functional as F


def sequence_mask(lengths: torch.Tensor, maximum: int | None = None):
    maximum = int(lengths.max()) if maximum is None else maximum
    return torch.arange(maximum, device=lengths.device)[None] < lengths[:, None]


class CausalConv1d(nn.Conv1d):
    def __init__(self, *args, **kwargs):
        kwargs.pop('padding', None)
        super().__init__(*args, padding=0, **kwargs)
        self.left_context = (self.kernel_size[0] - 1) * self.dilation[0]

    def forward(self, x):
        return super().forward(F.pad(x, (self.left_context, 0)))


class LowPass(nn.Module):
    """Fixed causal windowed-sinc anti-alias filter; no learned bypass."""
    def __init__(self, channels, factor=2):
        super().__init__()
        taps = 2 * factor + 1
        pos = torch.arange(taps, dtype=torch.float32) - (taps - 1) / 2
        cutoff = .45 / factor
        kernel = 2 * cutoff * torch.sinc(2 * cutoff * pos) * torch.hann_window(taps, periodic=False)
        kernel = kernel / kernel.sum()
        self.register_buffer('kernel', kernel[None, None].repeat(channels, 1, 1))
        self.left_context = taps - 1
        self.channels = channels

    def forward(self, x):
        return F.conv1d(F.pad(x, (self.left_context, 0)), self.kernel.to(x), groups=self.channels)


class AliasFreeSnake(nn.Module):
    """Two-times oversampling and low-pass filtering around SnakeBeta."""
    left_context = 4
    def __init__(self, channels):
        super().__init__()
        self.log_alpha = nn.Parameter(torch.zeros(1, channels, 1))
        self.log_beta = nn.Parameter(torch.zeros(1, channels, 1))
        self.before = LowPass(channels, 2)
        self.after = LowPass(channels, 2)

    def forward(self, x):
        y = self.before(x.repeat_interleave(2, dim=-1))
        a, b = self.log_alpha.exp(), self.log_beta.exp()
        y = y + torch.sin(a * y).square() / b.clamp_min(1e-5)
        return self.after(y)[..., ::2]


class MultiReceptiveBlock(nn.Module):
    left_context = 10
    def __init__(self, channels, expansion=2):
        super().__init__()
        self.activation = AliasFreeSnake(channels)
        self.branches = nn.ModuleList([CausalConv1d(channels, channels, 3, dilation=d, groups=channels) for d in (1, 3)])
        self.mix = nn.Sequential(nn.Conv1d(channels, channels * expansion, 1), nn.SiLU(), nn.Conv1d(channels * expansion, channels, 1))

    def forward(self, x):
        h = self.activation(x)
        h = sum(layer(h) for layer in self.branches) / len(self.branches)
        return x + self.mix(h) / math.sqrt(2)


class SequenceBlock(nn.Module):
    """Per-frame normalization and causal depthwise convolution, O(TW)."""
    def __init__(self, width, dilation=1, expansion=4):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.conv = CausalConv1d(width, width, 3, dilation=dilation, groups=width)
        self.ff = nn.Sequential(nn.Linear(width, expansion * width), nn.SiLU(), nn.Linear(expansion * width, width))
        self.left_context = 2 * dilation

    def forward(self, x, mask=None):
        h = self.conv(self.norm(x).transpose(1, 2)).transpose(1, 2)
        x = x + self.ff(h)
        return x if mask is None else x * mask[..., None]
