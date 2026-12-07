"""Compact semantic VAE for the renderer target (replaces the 128-d waveform-phase codec latent).

  encoder   16 kHz audio -> log-mel (mel.py; 100 Hz, 80 bins: phase-free by construction) -> non-causal ConvNeXt -> 50 Hz,
            LATENT_DIM values per frame, batch-normalised without affine (every latent dimension has zero mean / unit variance,
            so the flow needs no separate normaliser)
  bottleneck  z = mu + sigma * eps with a fixed noise level sigma ~ U(sigma_min, sigma_max) per sample (sigma-VAE style, as in
            VibeVoice): unit signal power + fixed noise = a hard rate limit, and the decoder never learns to rely on detail
            finer than the noise, i.e. it is robust to the errors of a generated latent
  semantics   a single linear map of mu must predict mHuBERT-147 layer-9 features of the same frame (cosine loss), so the latent
            geometry is aligned with phonetic content (Semantic-VAE / CALM / VA-VAE)
  decoder   the causal iSTFT decoder of decoder/model.py on the latent (GAN + multi-scale mel loss, no waveform/complex loss)"""
import os
import sys
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / 'decoder'))
from mel import N_MELS, StackedMel  # noqa: E402
from model import CausalVocosDecoder  # noqa: E402

TEACHER = Path(os.environ.get('AF_MHUBERT', 'mhubert-147'))      # semantic teacher of the 32-d VAE (training the VAE only): a local copy of utter-project/mHuBERT-147


class Block(nn.Module):
    def __init__(self, dim, inter, k=7):
        super().__init__()
        self.dw = nn.Conv1d(dim, dim, k, padding=k // 2, groups=dim)
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.pw1, self.pw2 = nn.Linear(dim, inter), nn.Linear(inter, dim)
        self.gamma = nn.Parameter(0.1 * torch.ones(dim))

    def forward(self, x):                                   # [B, C, T]
        h = self.dw(x).transpose(1, 2)
        return x + (self.gamma * self.pw2(F.gelu(self.pw1(self.norm(h))))).transpose(1, 2)


class Encoder(nn.Module):
    def __init__(self, latent_dim=32, dim=512, n100=4, n50=4):
        super().__init__()
        self.stem = nn.Conv1d(N_MELS, dim, 7, padding=3)
        self.blocks100 = nn.Sequential(*[Block(dim, 3 * dim) for _ in range(n100)])
        self.down = nn.Conv1d(dim, dim, 2, stride=2)
        self.blocks50 = nn.Sequential(*[Block(dim, 3 * dim) for _ in range(n50)])
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.head = nn.Linear(dim, latent_dim)
        self.bn = nn.BatchNorm1d(latent_dim, affine=False, momentum=0.01)

    def forward(self, m):                                   # normalised log-mel [B, 2T, 80] -> [B, T, D]
        x = self.blocks50(self.down(self.blocks100(self.stem(m.transpose(1, 2)))))
        return self.bn(self.head(self.norm(x.transpose(1, 2))).transpose(1, 2)).transpose(1, 2)


class SemVAE(nn.Module):
    def __init__(self, latent_dim=32, enc_dim=512, dim=1024, inter=3072, n50=4, n100=12, window='centered-past', teacher_dim=768):
        super().__init__()
        self.latent_dim = latent_dim
        self.feat = StackedMel()
        self.encoder = Encoder(latent_dim, enc_dim)
        self.proj = nn.Linear(latent_dim, teacher_dim)
        self.tnorm = nn.BatchNorm1d(teacher_dim, affine=False, momentum=0.01)
        self.decoder = CausalVocosDecoder(latent_dim=latent_dim, dim=dim, inter=inter, n50=n50, n100=n100, window=window)
        self.frozen = False

    def freeze_encoder(self):
        self.frozen = True
        for m in (self.encoder, self.proj, self.tnorm):
            m.requires_grad_(False).eval()
        return self

    def train(self, mode=True):
        super().train(mode)
        if self.frozen:
            for m in (self.encoder, self.proj, self.tnorm):
                m.eval()
        return self

    def encode(self, y):                                    # y [B, 320 T] at 16 kHz -> mu [B, T, D]
        m = (self.feat.logmel(y) - self.feat.mean) / self.feat.std
        return self.encoder(m)

    def decode(self, z):                                    # [B, T, D] -> [B, 320 T]
        return self.decoder(z.transpose(1, 2))

    def forward(self, y, sigma, teacher=None):
        with torch.set_grad_enabled(self.training and not self.frozen):
            mu = self.encode(y)
        y_hat = self.decode(mu + sigma * torch.randn_like(mu))
        if teacher is None or self.frozen:
            return y_hat, mu.new_zeros(())
        t = self.tnorm(teacher.transpose(1, 2)).transpose(1, 2)
        return y_hat, (1 - F.cosine_similarity(self.proj(mu), t, dim=-1)).mean()


class Teacher(nn.Module):
    """frozen mHuBERT-147, hidden state after `layer` transformer layers, one frame per latent frame"""
    def __init__(self, path=TEACHER, layer=9):
        super().__init__()
        from transformers import HubertModel
        self.m = HubertModel.from_pretrained(str(path))
        self.m.encoder.layers = self.m.encoder.layers[:layer]
        self.requires_grad_(False).eval()

    @torch.no_grad()
    def forward(self, y):                                   # [B, 320 T] -> [B, T, 768]
        y = (y - y.mean(-1, keepdim=True)) / (y.std(-1, keepdim=True) + 1e-5)
        h = self.m(F.pad(y, (40, 40))).last_hidden_state
        assert h.shape[1] == y.shape[1] // 320, (h.shape, y.shape)
        return h.float()


def load_semvae(path, device='cpu', ema=True):
    s = torch.load(path, map_location='cpu', weights_only=False); a = s['args']
    g = SemVAE(a['latent_dim'], a['enc_dim'], a['dim'], a['inter'], a['n50'], a['n100'], a.get('window', 'centered-past'))
    g.load_state_dict(s['G_ema'] if ema and 'G_ema' in s else s['G'])
    return g.to(device).eval().requires_grad_(False), s['step']
