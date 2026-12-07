"""Sampled timing model (item 4 of the 2026-11-17 plan): a conditional flow-matching model of the durations and pauses of an utterance.

timing_v7.TimingModel7 predicts the median length of every phone, so every plan has about 70-80 % of the spread of speech and the same
regular rhythm (STATUS 2026-11-16 / 17).  Stretching that plan afterwards does not sound better (blind page ab3) and the timing of one
recording through forced alignment sounds worse (ab4); what is missing is a COHERENT sample: lengths and pauses drawn together, the way
they occur together (lengthening before a pause, hesitation before an English word).  Mehta et al., Interspeech 2024 (flow-matching duration
model): helps probabilistic acoustic models, most on spontaneous speech.

Same encoder inputs as TimingModel7 (phone, Barbet state, word end, speaker / style / tempo).  Per position two numbers are modelled jointly:
    z_d = (log duration in ticks - mean log duration of the symbol) / S_D            (not for BOS)
    z_p = (log(1 + pause ticks after the position) - P0) / S_P                       (no pause: log 1 = 0)
loss(b): flow matching on [z_d, z_p] (durations de-quantised with uniform noise); plan(b, rate, steps, temperature, generator): Euler from
temperature x noise -> integer ticks, the interface of TimingModel.plan.  temperature 0 = the path from zero noise (one regular plan, close to
the regression model); 1 = a sample of the learned distribution."""
import math
import numpy as np
import torch
from torch import nn

import timing_v7
from timing_v7 import TimingModel7

S_D, P0, S_P = 0.5, 1.0, 1.5


class TimingFlow(TimingModel7):
    def __init__(self, vocab_size, d=384, layers=6, heads=6, dropout=0.1, mu=None):
        super().__init__(vocab_size, d, layers, heads, dropout)
        self.x_in = nn.Linear(2, d); self.t_in = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, d)); self.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 2))
        self.register_buffer('mu', torch.as_tensor(mu if mu is not None else np.full(vocab_size + 1, 1.8, np.float32), dtype=torch.float32))

    def velocity(self, b, x, t):
        ids, mask = b['ids'], b['mask']; n = ids.shape[1]; B = len(ids); dev = ids.device
        spk = torch.where(b['spk_mask'][:, None], self.spk_in(b['spk'].float()), self.spk_null.expand(B, -1))
        style = torch.where(b['style_mask'][:, None], self.style_in(b['style'].reshape(B, -1).float()), self.style_null.expand(B, -1))
        tm = b.get('tempo_mask')
        tempo = self.tempo_null.expand(B, -1) if tm is None else torch.where(tm[:, None], self.tempo_in(b['tempo'].float()), self.tempo_null.expand(B, -1))
        freq = torch.exp(torch.arange(0, self.d, 2, device=dev) * (-math.log(10000.0) / self.d))
        te = self.t_in(torch.cat([(1000 * t[:, None] * freq).sin(), (1000 * t[:, None] * freq).cos()], -1))
        g = self.cond_norm(spk + style + tempo) + te
        pos = torch.arange(n, device=dev)[:, None] * freq; pe = torch.cat([pos.sin(), pos.cos()], -1)
        h = self.phone(ids) + self.final(b['final']) + self.state(b['states'].float()) * (ids != self.vocab_size)[..., None] + pe[None] + g[:, None] + self.x_in(x)
        return self.out(self.encoder(h, src_key_padding_mask=~mask))

    def target(self, b, noise=True):
        """[B,N,2] of the batch's own durations and pauses"""
        spoken = b['mask'] & (b['ids'] != self.vocab_size); d = b['dur'].float().clamp_min(1.0); p = b['pause'].float().clamp_min(0.0)
        if noise:                                                 # ticks are integers: spread each over its unit interval
            d = (d + torch.rand_like(d) - 0.5).clamp_min(0.5); p = torch.where(p > 0, (p + torch.rand_like(p) - 0.5).clamp_min(0.5), p)
        zd = (d.log() - self.mu[b['ids'].clamp_max(len(self.mu) - 1)]) / S_D * spoken; zp = (torch.log1p(p) - P0) / S_P
        if noise:
            zp = zp + 0.05 * torch.randn_like(zp) * (p == 0)
        return torch.stack([zd, zp], -1) * b['mask'][..., None]

    def loss(self, b):
        x1 = self.target(b); x0 = torch.randn_like(x1); t = torch.sigmoid(torch.randn(len(x1), device=x1.device))        # logit-normal times
        xt = (1 - t[:, None, None]) * x0 + t[:, None, None] * x1; v = self.velocity(b, xt, t).float(); e = (v - (x1 - x0)) ** 2
        spoken = (b['mask'] & (b['ids'] != self.vocab_size)).float(); m = b['mask'].float()
        ld = (e[..., 0] * spoken).sum() / spoken.sum(); lp = (e[..., 1] * m).sum() / m.sum()
        return ld + lp, dict(dur=ld.detach(), bce=torch.zeros((), device=ld.device), pause=lp.detach())

    @torch.no_grad()
    def sample(self, b, steps=16, temperature=1.0, generator=None):
        shape = (*b['ids'].shape, 2); x = torch.randn(shape, device=b['ids'].device, generator=generator) * temperature
        for k in range(steps):
            t = torch.full((shape[0],), k / steps, device=x.device); x = x + self.velocity(b, x, t).float() / steps
        return x

    @torch.no_grad()
    def plan(self, b, rate=1.0, threshold=0.5, edge=(25, 28), steps=16, temperature=1.0, generator=None, longest=(80, 150)):
        """-> integer ticks per position: phone durations [B,N] (0 for BOS) and pauses [B,N]; the interface of timing.TimingModel.plan
        (`threshold` is unused: a pause is there when the sampled value says at least 2 ticks).  edge: the silence before the first and
        after the last phone is not left to the draw (training windows start / end arbitrarily, a draw is often 5-8 ticks and sentences
        then follow each other too closely); 25-28 ticks is what the regression model plans (measured 0.27 s on an evaluation panel).
        longest: the limits of a phone and of a pause in ticks."""
        x = self.sample(b, steps, temperature, generator); spoken = b['ids'] != self.vocab_size
        dur = ((x[..., 0] * S_D + self.mu[b['ids'].clamp_max(len(self.mu) - 1)]).exp() / rate).round().clamp(2, longest[0]).long() * spoken
        p = torch.expm1((x[..., 1] * S_P + P0).clamp(max=6.0)); pause = torch.where(p >= 2.0, (p / rate).round().clamp(3, longest[1]), torch.zeros_like(p)).long()
        last = b['mask'].sum(1) - 1; r = torch.arange(len(last), device=last.device)
        pause[:, 0] = pause[:, 0].clamp(*edge); pause[r, last] = pause[r, last].clamp(*edge)
        return dur * b['mask'], pause * b['mask']


def load_timing_flow(path, device):
    ck = torch.load(path, map_location='cpu', weights_only=True)
    model = TimingFlow(ck['ema']['phone.weight'].shape[0] - 1, **ck['config']); model.load_state_dict(ck['ema']); model.eval().requires_grad_(False)
    return model.to(device), ck['step']
