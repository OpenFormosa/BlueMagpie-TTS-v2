"""Loaders of the 128-d waveform VAE of the base system: its encoder, the 16 kHz decoder and the latent statistics, from the bundle."""
import sys
from pathlib import Path
import torch
HERE = Path(__file__).resolve().parent
for p in (HERE, HERE.parent / 'renderer-v2', HERE.parent / 'src'):
    sys.path.insert(0, str(p))
from common import G  # noqa: E402
from model import CausalVocosDecoder  # noqa: E402


def latent_stats():
    d = torch.load(G / 'codec128_normalization.pt', map_location='cpu', weights_only=False)
    return d['mean'].float(), d['variance'].float().clamp(min=1e-8).sqrt()


def load_new(ckpt, dev):
    """the causal Vocos-style decoder (128-d latent at 50 Hz -> 16 kHz waveform) -> (model, step)"""
    s = torch.load(ckpt, map_location='cpu', weights_only=False); a = s['args']; mean, std = latent_stats()
    g = CausalVocosDecoder(dim=a['dim'], inter=a['inter'], n50=a['n50'], n100=a['n100'], latent_mean=mean, latent_std=std, window=a.get('window', 'centered-past'))
    g.load_state_dict(s['G_ema'] if 'G_ema' in s else s['G'])
    return g.to(dev).eval(), s['step']


def load_ema45000(dev):
    """the waveform VAE's encoder (48 kHz input, 50 Hz x 128)"""
    from barbet_speech.models.audio_vae import AudioVAE
    m = AudioVAE(width=56, latent_dim=128, depth=8, encoder_frame_end=True, decoder_upsample_mode='learned', encoder_downsample_mode='learned', weight_norm=True,
                 zero_conv_bias=True, residual_gain_init=0.01)
    sd = torch.load(G / 'codec128_encoder.pt', map_location='cpu', weights_only=False); sd = {k[len('codec.'):]: v for k, v in sd.items() if k.startswith('codec.')}
    missing, unexpected = m.load_state_dict(sd, strict=False)
    assert not unexpected and all(k.startswith('decoder.') for k in missing), (missing[:5], unexpected[:5])      # the bundle holds the encoder only
    return m.to(dev).eval()
