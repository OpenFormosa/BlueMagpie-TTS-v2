"""Masked spectral, variational, adversarial and rectified-flow objectives."""
from __future__ import annotations
from contextlib import contextmanager
from dataclasses import dataclass, replace
import math
import torch
from torch.nn import functional as F


@dataclass
class LossTerm:
    sum: torch.Tensor
    count: torch.Tensor

    @property
    def mean(self):
        return self.sum / self.count.clamp_min(1)


def masked_mse_term(prediction, target, mask):
    if prediction.shape != target.shape or mask.shape != prediction.shape[:2]:
        raise ValueError('prediction/target/frame mask contract mismatch')
    # At least 32 bits: the count of 2,048 frames x 32 dimensions is above the largest float16 (65,504). It became infinite there,
    # and the loss and its gradient became 0 without a warning.
    dtype = torch.promote_types(prediction.dtype, torch.float32)
    # where instead of multiplication prevents invalid NaN padding contaminating loss.
    delta = torch.where(mask[..., None], prediction.to(dtype) - target.to(dtype), 0)
    return LossTerm(delta.square().sum(), mask.sum().to(delta) * prediction.shape[-1])


def masked_mse(prediction, target, mask):
    return masked_mse_term(prediction, target, mask).mean


def mel_filterbank(n_fft, sample_rate=48000, n_mels=80, device=None, dtype=torch.float32):
    mel_max = 2595 * math.log10(1 + sample_rate / 2 / 700)
    edges = 700 * (10 ** (torch.linspace(0, mel_max, n_mels + 2, device=device, dtype=dtype) / 2595) - 1)
    freq = torch.linspace(0, sample_rate / 2, n_fft // 2 + 1, device=device, dtype=dtype)
    rise = (freq[None] - edges[:-2, None]) / (edges[1:-1] - edges[:-2]).clamp_min(1e-6)[:, None]
    fall = (edges[2:, None] - freq[None]) / (edges[2:] - edges[1:-1]).clamp_min(1e-6)[:, None]
    return torch.minimum(rise, fall).clamp_min(0)


def _spectrum(x, n_fft):
    x = x.float()
    if x.shape[-1] < n_fft:
        x = F.pad(x, (0, n_fft - x.shape[-1]))
    return torch.stft(x, n_fft, n_fft // 4, window=torch.hann_window(n_fft, device=x.device), center=False, return_complex=True).abs()


def reconstruction_loss(reconstruction, target, lengths=None, bandwidth_hz=None, *, sample_rate=48000,
                        resolutions=(256, 512, 1024), n_mels=40, spectral_rms_floor=0.0):
    """Per-record true-length spectra; missing high bands are excluded from targets.

    Returns named, differentiable losses. No phonological/SSL teacher is implied.
    """
    if reconstruction.shape != target.shape:
        raise ValueError('waveform reconstruction and target lengths differ')
    if not math.isfinite(spectral_rms_floor) or spectral_rms_floor < 0:
        raise ValueError('spectral_rms_floor must be finite and nonnegative')
    b, _, n = target.shape
    lengths = torch.full((b,), n, device=target.device, dtype=torch.long) if lengths is None else lengths
    bandwidth_hz = torch.full((b,), sample_rate / 2, device=target.device) if bandwidth_hz is None else bandwidth_hz
    if (bandwidth_hz <= 0).any() or (bandwidth_hz > sample_rate / 2).any():
        raise ValueError('invalid effective bandwidth')
    values = {'spectral_convergence': [], 'spectral_log': [], 'mel': [], 'waveform_l1': []}
    for i in range(b):
        length = int(lengths[i])
        if not 0 < length <= n:
            raise ValueError('invalid waveform lengths')
        y, x = reconstruction[i, 0, :length], target[i, 0, :length]
        y_band = bandlimit(y[None, None], bandwidth_hz[i:i + 1], sample_rate)[0, 0]
        x_band = bandlimit(x[None, None], bandwidth_hz[i:i + 1], sample_rate)[0, 0]
        values['waveform_l1'].append((y_band - x_band).abs().mean())
        for n_fft in resolutions:
            ys, xs = _spectrum(y, n_fft), _spectrum(x, n_fft)
            frequency_mask = torch.arange(n_fft // 2 + 1, device=x.device) * sample_rate / n_fft <= bandwidth_hz[i]
            ym, xm = ys[frequency_mask], xs[frequency_mask]
            # For a periodic Hann window, sum(window**2)=3*n_fft/8. This
            # converts an explicit waveform RMS floor to this spectrum's norm,
            # so a silent source cannot acquire an arbitrarily large weight.
            floor = max(1e-4, spectral_rms_floor * math.sqrt(xm.numel() * 3 * n_fft / 8))
            values['spectral_convergence'].append((ym - xm).norm() / xm.norm().clamp_min(floor))
            values['spectral_log'].append((ym.clamp_min(1e-4).log() - xm.clamp_min(1e-4).log()).abs().mean())
            bank = mel_filterbank(n_fft, sample_rate, n_mels, device=x.device)
            bank = bank * frequency_mask[None]
            supported = bank.sum(-1) > 0
            ymel, xmel = bank[supported] @ ys, bank[supported] @ xs
            values['mel'].append((ymel.clamp_min(1e-4).log() - xmel.clamp_min(1e-4).log()).abs().mean())
    losses = {key: torch.stack(value).mean() for key, value in values.items()}
    losses['reconstruction'] = losses['spectral_convergence'] + losses['spectral_log'] + losses['mel'] + losses['waveform_l1']
    return losses


def kl_loss(posterior, free_bits=0.0, warmup=1.0):
    if free_bits < 0 or not 0 <= warmup <= 1:
        raise ValueError('invalid KL schedule')
    element = .5 * (posterior.mean.square() + posterior.logvar.exp() - 1 - posterior.logvar)
    values = element[posterior.valid_mask]
    return values.mean(0).clamp_min(free_bits).sum() * warmup


def bandlimit(waveform, bandwidth_hz, sample_rate=48000):
    """Apply identically to real and fake in adversarial training for low-band data."""
    frequency = torch.fft.rfftfreq(waveform.shape[-1], 1 / sample_rate, device=waveform.device)
    mask = frequency[None, None] <= torch.as_tensor(bandwidth_hz, device=waveform.device).reshape(-1, 1, 1)
    return torch.fft.irfft(torch.fft.rfft(waveform.float()) * mask, n=waveform.shape[-1]).to(waveform.dtype)


def discriminator_loss(real_outputs, fake_outputs):
    return torch.stack([(real[0] - 1).square().mean() + fake[0].square().mean()
                        for real, fake in zip(real_outputs, fake_outputs)]).mean()


def generator_adversarial_loss(fake_outputs):
    return torch.stack([(fake[0] - 1).square().mean() for fake in fake_outputs]).mean()


def feature_matching_loss(real_outputs, fake_outputs):
    terms = [(real.detach() - fake).abs().mean() for r, f in zip(real_outputs, fake_outputs)
             for real, fake in zip(r[1], f[1])]
    return torch.stack(terms).mean()


@contextmanager
def frozen_parameters(module):
    flags = [p.requires_grad for p in module.parameters()]
    try:
        for p in module.parameters():
            p.requires_grad_(False)
        yield module
    finally:
        for p, flag in zip(module.parameters(), flags):
            p.requires_grad_(flag)


def flow_matching_loss(model, target, conditions, valid_mask, *, noise=None, t=None,
                       generation_mask=None, known_mask=None, soft_drop_probability=0.0, generator=None):
    target = target.detach()
    noise = torch.randn(target.shape, device=target.device, dtype=target.dtype, generator=generator) if noise is None else noise
    if noise.shape != target.shape:
        raise ValueError('held noise must match latent target')
    t = torch.rand(target.shape[0], device=target.device, dtype=target.dtype, generator=generator) if t is None else torch.as_tensor(t, device=target.device, dtype=target.dtype).expand(target.shape[0])
    if (t < 0).any() or (t > 1).any():
        raise ValueError('flow time must be in [0,1]')
    if known_mask is None:
        known_mask = conditions.known_mask
    if known_mask is not None:
        if (known_mask & ~valid_mask).any():
            raise ValueError('known region outside valid latent')
        # The training path and sampler use the same interpolated noise path.
        conditions = replace(conditions, known=target, known_mask=known_mask)
    if model.training and soft_drop_probability:
        drop = torch.rand((), device=target.device, generator=generator) < soft_drop_probability
        if bool(drop):
            conditions = conditions.drop_soft()
    z = ((1 - t[:, None, None]) * noise + t[:, None, None] * target) * valid_mask[..., None]
    prediction = model(z, t, conditions, valid_mask)
    loss_mask = valid_mask.clone() if generation_mask is None else valid_mask & generation_mask
    if known_mask is not None:
        loss_mask = loss_mask & ~known_mask
    if not loss_mask.any():
        raise ValueError('no generated frames for flow objective')
    term = masked_mse_term(prediction, target - noise, loss_mask)
    return term.mean, {'loss_sum': term.sum, 'valid_count': term.count, 't_mean': t.mean().detach()}


def waveform_identity_loss(waveform, reference_identity, verifier, lengths=None):
    """Verifier parameters frozen; waveform graph remains connected to renderer."""
    with frozen_parameters(verifier):
        embedding = verifier(waveform, lengths)
    target = F.normalize(reference_identity.detach(), dim=-1)
    return (1 - (F.normalize(embedding, dim=-1) * target).sum(-1)).mean()


def codec_generator_losses(real, fake, posterior, lengths, discriminator=None, *, bandwidth_hz=None,
                           kl_weight=1e-4, kl_warmup=1.0, free_bits=0.0, adversarial_weight=.1,
                           feature_weight=1.0, resolutions=(256, 512, 1024), waveform_l1_weight=1.0,
                           spectral_rms_floor=0.0, mel_weight=1.0):
    if not math.isfinite(waveform_l1_weight) or waveform_l1_weight <= 0:
        raise ValueError('waveform_l1_weight must be finite and positive')
    if not math.isfinite(mel_weight) or mel_weight <= 0:
        raise ValueError('mel_weight must be finite and positive')
    losses = reconstruction_loss(fake, real, lengths, bandwidth_hz, resolutions=resolutions, spectral_rms_floor=spectral_rms_floor)
    losses['kl'] = kl_loss(posterior, free_bits, kl_warmup)
    total = losses['reconstruction'] + kl_weight * losses['kl']
    if mel_weight != 1.0:
        losses['additional_mel_weight'] = (mel_weight - 1.0) * losses['mel']
        total = total + losses['additional_mel_weight']
    if waveform_l1_weight != 1.0:
        losses['additional_phase_sensitive_waveform_L1'] = (waveform_l1_weight - 1.0) * losses['waveform_l1']
        total = total + losses['additional_phase_sensitive_waveform_L1']
    if discriminator is not None:
        with frozen_parameters(discriminator):
            # Evaluate true lengths separately so batch padding cannot influence D.
            real_outputs, fake_outputs = [], []
            for index, length in enumerate(lengths):
                real_gan, fake_gan = real[index:index + 1, :, :int(length)], fake[index:index + 1, :, :int(length)]
                if bandwidth_hz is not None:
                    real_gan, fake_gan = bandlimit(real_gan, bandwidth_hz[index:index + 1]), bandlimit(fake_gan, bandwidth_hz[index:index + 1])
                real_outputs.extend(discriminator(real_gan))
                fake_outputs.extend(discriminator(fake_gan))
            losses['generator_adversarial'] = generator_adversarial_loss(fake_outputs)
            losses['feature_matching'] = feature_matching_loss(real_outputs, fake_outputs)
        total = total + adversarial_weight * losses['generator_adversarial'] + feature_weight * losses['feature_matching']
    losses['total'] = total
    return losses


def codec_discriminator_loss(real, fake, lengths, discriminator, bandwidth_hz=None):
    real = real.detach()
    fake = fake.detach()  # D backward never enters generator.
    real_outputs, fake_outputs = [], []
    for index, length in enumerate(lengths):
        real_gan, fake_gan = real[index:index + 1, :, :int(length)], fake[index:index + 1, :, :int(length)]
        if bandwidth_hz is not None:
            real_gan, fake_gan = bandlimit(real_gan, bandwidth_hz[index:index + 1]), bandlimit(fake_gan, bandwidth_hz[index:index + 1])
        real_outputs.extend(discriminator(real_gan))
        fake_outputs.extend(discriminator(fake_gan))
    return discriminator_loss(real_outputs, fake_outputs)
