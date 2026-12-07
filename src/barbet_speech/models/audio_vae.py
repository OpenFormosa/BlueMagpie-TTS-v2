"""Unconditional waveform VAE with explicit posterior, sample and padding contracts."""
from __future__ import annotations
from dataclasses import dataclass
import math
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.parametrizations import weight_norm as apply_weight_norm
from torch.utils.checkpoint import checkpoint
from .layers import CausalConv1d, LowPass, MultiReceptiveBlock, sequence_mask
from .waveform_decoder import WaveformDecoder


@dataclass
class Posterior:
    mean: torch.Tensor
    logvar: torch.Tensor
    lengths: torch.Tensor
    valid_mask: torch.Tensor
    sample_lengths: torch.Tensor

    @property
    def posterior_mean(self):
        return self.mean

    def sample(self, generator=None):
        noise = torch.randn(self.mean.shape, device=self.mean.device, dtype=self.mean.dtype, generator=generator)
        return (self.mean + torch.exp(.5 * self.logvar) * noise) * self.valid_mask[..., None]

    def statistics(self):
        values = self.mean[self.valid_mask]
        return {'posterior_mean': values.mean().detach(), 'posterior_logvar': self.logvar[self.valid_mask].mean().detach(),
                'latent_variance': values.var(dim=0, unbiased=False).mean().detach()}


class AudioVAE(nn.Module):
    @classmethod
    def from_config(cls, config, *, activation_checkpointing=False):
        value = config.get if isinstance(config, dict) else lambda key, default: getattr(config, key, default)
        return cls(width=value('width',4),latent_dim=value('latent_dim',128),depth=value('depth',1),
            sample_rate=value('sample_rate',48000),activation_checkpointing=activation_checkpointing,
            encoder_frame_end=value('encoder_frame_end',False),decoder_upsample_mode=value('decoder_upsample_mode','repeat'),
            decoder_output_nonlinearity=value('decoder_output_nonlinearity','tanh'),
            encoder_downsample_mode=value('encoder_downsample_mode','lowpass'),weight_norm=value('weight_norm',False),
            zero_conv_bias=value('zero_conv_bias',False),residual_gain_init=value('residual_gain_init',1.0))

    def __init__(self, width=4, latent_dim=128, strides=(5, 4, 4, 3, 4), depth=1, sample_rate=48000, *, activation_checkpointing=False,
                 encoder_frame_end=False, decoder_upsample_mode='repeat', decoder_output_nonlinearity='tanh',
                 encoder_downsample_mode='lowpass', weight_norm=False, zero_conv_bias=False, residual_gain_init=1.0):
        super().__init__()
        if sample_rate != 48000 or tuple(strides) != (5, 4, 4, 3, 4) or latent_dim != 128:
            raise ValueError('AudioVAE contract is fixed: 48kHz, 50Hz x 128 dimensions, hop960')
        self.sample_rate, self.latent_dim = sample_rate, latent_dim
        self.activation_checkpointing = activation_checkpointing
        self.encoder_frame_end = encoder_frame_end
        if encoder_downsample_mode not in {'lowpass','learned'}:
            raise ValueError('Unknown encoder_downsample_mode')
        if not 0 < residual_gain_init <= 1:
            raise ValueError('residual_gain_init must be within(0,1]')
        self.encoder_downsample_mode = encoder_downsample_mode
        self.hop_samples = math.prod(strides)
        self.latent_rate_hz = sample_rate // self.hop_samples
        self.analysis_lookahead_samples = self.hop_samples - 1 if encoder_frame_end else 0
        channels = [width * 2 ** i for i in range(len(strides) + 1)]
        self.input = CausalConv1d(1, channels[0], 7)
        self.stages = nn.ModuleList()
        rf, jump = 6, 1
        for i, stride in enumerate(strides):
            self.stages.append(nn.Sequential(*(MultiReceptiveBlock(channels[i]) for _ in range(depth)),
                                            LowPass(channels[i], stride) if encoder_downsample_mode == 'lowpass' else nn.Identity(),
                                            CausalConv1d(channels[i], channels[i + 1], 2 * stride + 1, stride=stride)))
            if encoder_frame_end:
                self.stages[-1][-1].left_context -= stride - 1
            rf += (depth * 10 + (4 if encoder_downsample_mode == 'lowpass' else 2) * stride) * jump
            jump *= stride
        self.posterior = nn.Conv1d(channels[-1], 2 * latent_dim, 1)
        self.encoder_receptive_field_samples = rf + 1
        self.analysis_left_context_samples = rf - self.analysis_lookahead_samples
        self.decoder = WaveformDecoder(latent_dim, width, strides, depth, activation_checkpointing=activation_checkpointing,
                                      upsample_mode=decoder_upsample_mode, output_nonlinearity=decoder_output_nonlinearity)
        # Learned analysis/synthesis filterbanks retain intra-frame phase.
        # The alias-filtered periodic activations remain in every residual block.
        for module in self.modules():
            if isinstance(module, (nn.Conv1d, nn.ConvTranspose1d)):
                if zero_conv_bias and module.bias is not None:
                    with torch.no_grad():
                        module.bias.zero_()
                if weight_norm:
                    apply_weight_norm(module)
        with torch.no_grad():
            for module in self.modules():
                if isinstance(module, MultiReceptiveBlock):
                    layer = module.mix[-1]
                    if weight_norm:
                        layer.parametrizations.weight.original0.mul_(residual_gain_init)
                    else:
                        layer.weight.mul_(residual_gain_init)

    def encode(self, waveform, lengths=None):
        if waveform.ndim != 3 or waveform.shape[1] != 1 or waveform.shape[-1] == 0:
            raise ValueError('waveform must be non-empty [B,1,N]')
        lengths = torch.full((waveform.shape[0],), waveform.shape[-1], device=waveform.device, dtype=torch.long) if lengths is None else torch.as_tensor(lengths, device=waveform.device, dtype=torch.long)
        if lengths.shape != (waveform.shape[0],) or (lengths <= 0).any() or (lengths > waveform.shape[-1]).any():
            raise ValueError('invalid waveform lengths')
        if self.encoder_frame_end:
            waveform = F.pad(waveform, (0, (-waveform.shape[-1]) % self.hop_samples))
        h = self.input(waveform * sequence_mask(lengths, waveform.shape[-1])[:, None])
        for stage in self.stages:
            if self.activation_checkpointing and self.training and torch.is_grad_enabled():
                for layer in stage:
                    h = checkpoint(layer, h, use_reentrant=False) if isinstance(layer, MultiReceptiveBlock) else layer(h)
            else:
                h = stage(h)
        mean, logvar = self.posterior(h).transpose(1, 2).chunk(2, dim=-1)
        latent_lengths = (lengths + self.hop_samples - 1) // self.hop_samples
        valid = sequence_mask(latent_lengths, mean.shape[1])
        return Posterior(mean * valid[..., None], logvar.clamp(-12, 8) * valid[..., None], latent_lengths, valid, lengths)

    def decode(self, latent, sample_lengths=None):
        return self.decoder(latent, sample_lengths)

    def forward(self, waveform, lengths=None, *, sample=True, generator=None, noise_scale=1.0):
        if not isinstance(noise_scale, (float, int)) or not math.isfinite(noise_scale) or not 0 <= noise_scale <= 1:
            raise ValueError('posterior noise_scale must be finite and within[0,1]')
        posterior = self.encode(waveform, lengths)
        latent = posterior.sample(generator) if sample and noise_scale > 0 else posterior.mean
        if sample and 0 < noise_scale < 1:
            latent = posterior.mean + noise_scale * (latent - posterior.mean)
        return self.decode(latent, posterior.sample_lengths), posterior


class LatentNormalizer(nn.Module):
    def __init__(self, latent_dim=128, variance_floor=1e-5):
        super().__init__()
        self.register_buffer('mean', torch.zeros(latent_dim))
        self.register_buffer('variance', torch.ones(latent_dim))
        self.register_buffer('count', torch.tensor(0, dtype=torch.long))
        self.variance_floor = variance_floor

    @torch.no_grad()
    def fit(self, latent, mask, *, split):
        if split != 'train':
            raise ValueError('normalization statistics must use train split only')
        values = latent[mask].float()
        if values.shape[0] == 0:
            raise ValueError('no valid train frames')
        self.mean.copy_(values.mean(0))
        self.variance.copy_(values.var(0, unbiased=False).clamp_min(self.variance_floor))
        self.count.fill_(values.shape[0])

    def forward(self, x):
        if self.count.item() == 0:
            raise ValueError('latent normalization has not been fitted')
        return (x - self.mean) / self.variance.clamp_min(self.variance_floor).sqrt()

    def inverse(self, x):
        if self.count.item() == 0:
            raise ValueError('latent normalization has not been fitted')
        return x * self.variance.clamp_min(self.variance_floor).sqrt() + self.mean
