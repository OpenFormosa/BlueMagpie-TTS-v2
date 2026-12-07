"""Causal iSTFT decoder (16 kHz) for the frozen EMA45000 50 Hz x 128 latent space.

No transposed-convolution waveform upsampling: the backbone runs at 50 Hz then 100 Hz frame
rate and an iSTFT head (n_fft 640, hop 160) synthesises 16 kHz audio, so no imaging tones
(9.6 / 19.2 kHz) can be produced.  48 kHz output = band-limited resampling of the 16 kHz
waveform (all training audio is 16 kHz, i.e. <= 8 kHz content).

Causality: every conv is left-padded; 100 Hz frame j depends only on latent frames <= floor(j/2).
iSTFT window mode (see CausalISTFT): 'centered-past' (v1) gives each output sample contributions
from up to 3 later 100 Hz frames = decoder lookahead of up to 2 latent frames (40 ms);
'strict' gives zero decoder lookahead.  The encoder sees its whole frame (lookahead 959 @ 48 kHz).
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class CausalConv1d(nn.Conv1d):
    def __init__(self, cin, cout, k, dilation=1, groups=1, bias=True):
        super().__init__(cin, cout, k, dilation=dilation, groups=groups, bias=bias)
        self.left = (k - 1) * dilation

    def forward(self, x):
        return super().forward(F.pad(x, (self.left, 0)))


class ConvNeXtBlock(nn.Module):
    def __init__(self, dim, inter, k=7, layer_scale=1e-2):
        super().__init__()
        self.dw = CausalConv1d(dim, dim, k, groups=dim)
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.pw1 = nn.Linear(dim, inter)
        self.pw2 = nn.Linear(inter, dim)
        self.gamma = nn.Parameter(layer_scale * torch.ones(dim))

    def forward(self, x):  # x: B, C, T
        r = x
        x = self.dw(x).transpose(1, 2)
        x = self.pw2(F.gelu(self.pw1(self.norm(x))))
        return r + (self.gamma * x).transpose(1, 2)


class CausalISTFT(nn.Module):
    """window='centered-past': frame j covers [hop*j-(n_fft-hop), hop*j+hop) -> each sample also receives the
    next (n_fft/hop - 1) frames (lookahead 3 frames @100 Hz = 30 ms, i.e. up to 2 latent frames).
    window='strict': frame j covers [hop*j, hop*j+n_fft) -> a sample only receives frames <= its own frame
    (zero decoder lookahead; streaming-exact)."""
    def __init__(self, n_fft=640, hop=160, window='centered-past'):
        super().__init__()
        assert window in ('centered-past', 'strict')
        self.n_fft, self.hop, self.mode = n_fft, hop, window
        self.register_buffer('window', torch.hann_window(n_fft, periodic=True), persistent=False)

    def forward(self, spec):  # spec: B, n_fft//2+1, Fr complex
        B, _, Fr = spec.shape
        frames = torch.fft.irfft(spec, n=self.n_fft, dim=1) * self.window[None, :, None]  # B, n_fft, Fr
        out_len = (Fr - 1) * self.hop + self.n_fft
        y = F.fold(frames, output_size=(1, out_len), kernel_size=(1, self.n_fft), stride=(1, self.hop))[:, 0, 0]
        wsq = self.window.square()[None, :, None].expand(1, -1, Fr)
        env = F.fold(wsq, output_size=(1, out_len), kernel_size=(1, self.n_fft), stride=(1, self.hop))[:, 0, 0]
        y = y / env.clamp(min=1e-5)
        # frame j covers [hop*j - (n_fft-hop), hop*j + hop): drop the first n_fft-hop samples
        start = self.n_fft - self.hop if self.mode == 'centered-past' else 0
        return y[:, start:start + Fr * self.hop]


class CausalVocosDecoder(nn.Module):
    def __init__(self, latent_dim=128, dim=768, inter=2304, n50=4, n100=8, n_fft=640, hop=160,
                 latent_mean=None, latent_std=None, window='centered-past'):
        super().__init__()
        self.register_buffer('latent_mean', torch.zeros(latent_dim) if latent_mean is None else latent_mean.float())
        self.register_buffer('latent_std', torch.ones(latent_dim) if latent_std is None else latent_std.float())
        self.stem = CausalConv1d(latent_dim, dim, 7)
        self.blocks50 = nn.ModuleList([ConvNeXtBlock(dim, inter) for _ in range(n50)])
        self.up = nn.ConvTranspose1d(dim, dim, 2, stride=2)  # frame-level 50 -> 100 Hz, causal
        self.blocks100 = nn.ModuleList([ConvNeXtBlock(dim, inter) for _ in range(n100)])
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.n_bins = n_fft // 2 + 1
        self.head = nn.Linear(dim, 2 * self.n_bins)
        self.istft = CausalISTFT(n_fft, hop, window)
        self.samples_per_latent = 2 * hop

    def forward(self, z):  # z: B, 128, T (raw posterior mean)
        x = (z - self.latent_mean[None, :, None]) / self.latent_std[None, :, None]
        x = self.stem(x)
        for b in self.blocks50:
            x = b(x)
        x = self.up(x)
        for b in self.blocks100:
            x = b(x)
        x = self.head(self.norm(x.transpose(1, 2))).transpose(1, 2).float()
        logmag, phase = x[:, :self.n_bins], x[:, self.n_bins:]
        mag = torch.exp(logmag.clamp(max=8.0))
        spec = torch.polar(mag, phase)
        return self.istft(spec)  # B, 320*T


# ---------------------------------------------------------------- discriminators
class DiscriminatorP(nn.Module):
    def __init__(self, period):
        super().__init__()
        self.period = period
        ch = [1, 32, 128, 512, 1024, 1024]
        self.convs = nn.ModuleList()
        for i in range(5):
            s = 3 if i < 4 else 1
            self.convs.append(nn.utils.parametrizations.weight_norm(
                nn.Conv2d(ch[i], ch[i + 1], (5, 1), (s, 1), padding=(2, 0))))
        self.post = nn.utils.parametrizations.weight_norm(nn.Conv2d(1024, 1, (3, 1), 1, padding=(1, 0)))

    def forward(self, x):
        fmap = []
        b, t = x.shape
        if t % self.period:
            x = F.pad(x, (0, self.period - t % self.period), mode='reflect')
        x = x.view(b, 1, -1, self.period)
        for c in self.convs:
            x = F.leaky_relu(c(x), 0.1)
            fmap.append(x)
        x = self.post(x)
        fmap.append(x)
        return x.flatten(1), fmap


class DiscriminatorR(nn.Module):
    def __init__(self, n_fft, hop, win):
        super().__init__()
        self.n_fft, self.hop, self.win = n_fft, hop, win
        self.register_buffer('window', torch.hann_window(win), persistent=False)
        wn = nn.utils.parametrizations.weight_norm
        self.convs = nn.ModuleList([
            wn(nn.Conv2d(1, 32, (3, 9), padding=(1, 4))),
            wn(nn.Conv2d(32, 32, (3, 9), stride=(1, 2), padding=(1, 4))),
            wn(nn.Conv2d(32, 32, (3, 9), stride=(1, 2), padding=(1, 4))),
            wn(nn.Conv2d(32, 32, (3, 9), stride=(1, 2), padding=(1, 4))),
            wn(nn.Conv2d(32, 32, (3, 3), padding=(1, 1))),
        ])
        self.post = wn(nn.Conv2d(32, 1, (3, 3), padding=(1, 1)))

    def forward(self, x):
        s = torch.stft(x.float(), self.n_fft, self.hop, self.win, self.window, center=True, return_complex=True)
        x = s.abs().clamp(min=1e-5).pow(0.3).unsqueeze(1).transpose(2, 3)  # B,1,T,F
        fmap = []
        for c in self.convs:
            x = F.leaky_relu(c(x), 0.1)
            fmap.append(x)
        x = self.post(x)
        fmap.append(x)
        return x.flatten(1), fmap


class Discriminators(nn.Module):
    def __init__(self):
        super().__init__()
        self.mpd = nn.ModuleList([DiscriminatorP(p) for p in (2, 3, 5, 7, 11)])
        self.mrd = nn.ModuleList([DiscriminatorR(1024, 256, 1024), DiscriminatorR(512, 128, 512),
                                  DiscriminatorR(256, 64, 256)])

    def forward(self, x):
        outs = []
        for d in list(self.mpd) + list(self.mrd):
            outs.append(d(x))
        return outs


# ---------------------------------------------------------------- losses
class MelLoss(nn.Module):
    def __init__(self, sr=16000, scales=((256, 64, 40), (512, 128, 80), (1024, 256, 80), (2048, 512, 128))):
        super().__init__()
        import torchaudio
        self.mels = nn.ModuleList([torchaudio.transforms.MelSpectrogram(
            sample_rate=sr, n_fft=n, hop_length=h, win_length=n, n_mels=m, f_min=0.0, f_max=8000.0,
            power=1.0, center=True, norm='slaney', mel_scale='slaney') for n, h, m in scales])

    def forward(self, y_hat, y):
        loss = 0.0
        for m in self.mels:
            loss = loss + F.l1_loss(torch.log(m(y_hat.float()).clamp(min=1e-5)), torch.log(m(y.float()).clamp(min=1e-5)))
        return loss / len(self.mels)


def complex_stft_loss(y_hat, y, scales=((512, 128), (1024, 256)), c=0.3):
    """L1 on power-law compressed complex spectra (magnitude^c with the true phase): phase-aware."""
    loss = 0.0
    for n, h in scales:
        w = torch.hann_window(n, device=y.device)
        a = torch.stft(y_hat.float(), n, h, n, w, center=True, return_complex=True)
        b = torch.stft(y.float(), n, h, n, w, center=True, return_complex=True)
        a = a.abs().clamp(min=1e-7).pow(c) * torch.exp(1j * a.angle())
        b = b.abs().clamp(min=1e-7).pow(c) * torch.exp(1j * b.angle())
        loss = loss + (a - b).abs().mean() + F.l1_loss(a.abs(), b.abs())
    return loss / len(scales)


def d_loss_fn(real_outs, fake_outs):
    loss = 0.0
    for (r, _), (f, _) in zip(real_outs, fake_outs):
        loss = loss + torch.mean((1 - r) ** 2) + torch.mean(f ** 2)
    return loss


def g_adv_fm(real_outs, fake_outs):
    adv, fm = 0.0, 0.0
    for (r, rf), (f, ff) in zip(real_outs, fake_outs):
        adv = adv + torch.mean((1 - f) ** 2)
        for a, b in zip(rf, ff):
            fm = fm + F.l1_loss(b, a.detach())
    return adv, fm
