"""Phase-free target for the renderer: stacked log-mel at the latent frame rate.

16 kHz audio -> STFT (n_fft 640, hop 160, hann) magnitude -> 80 slaney mel bins (0-8 kHz) -> log(max(., FLOOR)) -> per-bin
normalisation (mel_stats.pt) -> two consecutive 100 Hz frames per 50 Hz latent frame = 160 values.
100 Hz frame j is centred at sample 160 j + 80, so latent frame k (samples [320 k, 320 k + 320)) holds the frames centred at
its quarter points.  Unlike the codec latent this is invariant to polarity and (almost) to small time shifts."""
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F

N_FFT, HOP, N_MELS, FLOOR = 640, 160, 80, 1e-5
DIM = 2 * N_MELS
STATS = Path(__file__).resolve().parent / 'mel_stats.pt'


class StackedMel(nn.Module):
    def __init__(self, stats=True):
        super().__init__()
        import torchaudio
        fb = torchaudio.functional.melscale_fbanks(N_FFT // 2 + 1, 0.0, 8000.0, N_MELS, 16000, norm='slaney', mel_scale='slaney')
        self.register_buffer('fb', fb, persistent=False)                       # [321, 80]
        self.register_buffer('window', torch.hann_window(N_FFT, periodic=True), persistent=False)
        s = torch.load(STATS, map_location='cpu', weights_only=True) if stats and STATS.exists() else None
        self.register_buffer('mean', torch.zeros(N_MELS) if s is None else s['mean'].float(), persistent=False)
        self.register_buffer('std', torch.ones(N_MELS) if s is None else s['std'].float(), persistent=False)

    def logmel(self, y):                      # y [B, 320*T] -> [B, 2T, 80] (not normalised)
        y = y.float()
        assert y.shape[-1] % (2 * HOP) == 0
        y = F.pad(y[:, None], (N_FFT // 2 - HOP // 2, N_FFT // 2 + HOP // 2), mode='reflect')[:, 0]
        spec = torch.stft(y, N_FFT, HOP, N_FFT, self.window, center=False, return_complex=True).abs()[:, :, :-1]
        return torch.log((spec.transpose(1, 2) @ self.fb).clamp(min=FLOOR))

    def forward(self, y):                     # -> [B, T, 160] normalised
        m = (self.logmel(y) - self.mean) / self.std
        return m.reshape(m.shape[0], -1, DIM)

    def denorm(self, z):                      # [B, T, 160] -> log-mel [B, 2T, 80]
        return z.reshape(z.shape[0], -1, N_MELS) * self.std + self.mean
