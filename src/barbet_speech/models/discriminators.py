"""Multi-period and multi-resolution spectral adversaries."""
import torch
from torch import nn
from torch.nn import functional as F


class PeriodDiscriminator(nn.Module):
    def __init__(self, period, width=8):
        super().__init__()
        self.period = period
        self.layers = nn.ModuleList([nn.Conv2d(1, width, (5, 1), (3, 1), (2, 0)),
                                     nn.Conv2d(width, width * 2, (5, 1), (3, 1), (2, 0)),
                                     nn.Conv2d(width * 2, width * 4, (3, 1), padding=(1, 0)),
                                     nn.Conv2d(width * 4, 1, (3, 1), padding=(1, 0))])

    def forward(self, waveform):
        pad = (-waveform.shape[-1]) % self.period
        x = F.pad(waveform, (0, pad)).reshape(waveform.shape[0], 1, -1, self.period)
        features = []
        for layer in self.layers:
            x = F.leaky_relu(layer(x), .1)
            features.append(x)
        return x, features


class SpectralDiscriminator(nn.Module):
    def __init__(self, n_fft, width=8):
        super().__init__()
        self.n_fft = n_fft
        self.register_buffer('window', torch.hann_window(n_fft))
        self.layers = nn.ModuleList([nn.Conv2d(2, width, 3, padding=1),
                                     nn.Conv2d(width, width * 2, 3, stride=(2, 1), padding=1),
                                     nn.Conv2d(width * 2, 1, 3, padding=1)])

    def forward(self, waveform):
        x = waveform[:, 0]
        if x.shape[-1] < self.n_fft:
            x = F.pad(x, (0, self.n_fft - x.shape[-1]))
        z = torch.stft(x.float(), self.n_fft, hop_length=self.n_fft // 4, window=self.window.float(), center=False, return_complex=True)
        x = torch.stack((z.real, z.imag), dim=1).to(waveform.dtype)
        features = []
        for layer in self.layers:
            x = F.leaky_relu(layer(x), .1)
            features.append(x)
        return x, features


class DiscriminatorBank(nn.Module):
    def __init__(self, width=8, periods=(2, 3, 5, 7, 11), resolutions=(256, 512, 1024)):
        super().__init__()
        self.periods = nn.ModuleList(PeriodDiscriminator(p, width) for p in periods)
        self.spectra = nn.ModuleList(SpectralDiscriminator(n, width) for n in resolutions)

    def forward(self, waveform):
        return [d(waveform) for d in [*self.periods, *self.spectra]]
