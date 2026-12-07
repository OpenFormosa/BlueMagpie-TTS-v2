"""Timing model v7 = renderer-v5/timing.TimingModel + two things the weakness analysis of 2026-11-15 asked for (STATUS.md):

1. the stressed English vowels of english_stress (vocabulary_v7: the v6 vocabulary + 15 symbols, BOS moves to the end);
2. a tempo condition.  The median regression of v6 gives every voice a fast average tempo (generated / original length 0.91, slow
   speakers 17 % faster, pauses a quarter shorter) because the speaker embedding says little about tempo.  v7 is told
       tau = mean over the spoken phones of (log duration - mean log duration of that symbol)        "how slow"
       pi  = pause time inside the utterance / (speech + those pauses)                               "how much pausing"
   (standardised with data/logdur_v7.json; learned null when not given).  Training takes them from the record itself; at inference
   they come from the cloning reference through TempoEstimator (audio -> tau, pi, no transcript), from the caller, or are 0 / 0 = the
   average speaker of the corpus.  The model stays deterministic: with the true durations of a recording UTMOS drops (2.63 -> 2.38)
   and CER doubles, so the regular rhythm of the median model is kept and only its level is set.
load_timing(path, device) reads v5 / v6 / v7 checkpoints; vocabulary_of(model) is the symbol table that goes with it."""
import json, math, sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / 'renderer-v5')); sys.path.insert(0, str(HERE.parent / 'renderer-v2'))
import timing  # noqa: E402
from timing import TimingModel, vocabulary  # noqa: E402
from english import SYMBOLS  # noqa: E402
from english_stress import STRESS_SYMBOLS, base  # noqa: E402

SIL = timing.SIL


def vocabulary_v6():
    v = vocabulary(); return {**v, **{s: len(v) + k for k, s in enumerate(SYMBOLS)}}


def vocabulary_v7():
    v = vocabulary(); return {**v, **{s: len(v) + k for k, s in enumerate(SYMBOLS + STRESS_SYMBOLS)}}


def vocabulary_v8():
    """v7 + the Taiwanese phone rows (nan/tl_phones.py: 'nan_u200' ...): Mandarin, English and Taiwanese phones in one timing model"""
    sys.path.insert(0, str(HERE.parent / 'nan'))
    from tl_phones import ROW, SYMBOLS as TL
    v = vocabulary_v7(); return {**v, **{ROW[s]: len(v) + k for k, s in enumerate(TL)}}


def stats():
    st = json.loads((HERE / 'data/logdur_v7.json').read_text()); tl = HERE.parent / 'nan/data/tl_logdur.json'
    if tl.exists():                                           # mean log length of the Taiwanese phone rows (nan/phone_table.py)
        st['mu'].update(json.loads(tl.read_text())['mu'])
    return st


def mu_table(vocab, st=None):
    """mean log duration per symbol id (size len(vocab) + 1: the last row is BOS and never read)"""
    st = st or stats(); mu = np.full(len(vocab) + 1, 1.8, np.float32)
    for s, k in vocab.items():
        mu[k] = st['mu'].get(s, st['mu'].get(base(s), 1.8))
    return mu


def tempo_raw(ids, dur, pause_inner, mu):
    """ids, dur (ticks) of the spoken phones, total pause ticks strictly inside the utterance -> (tau, pi)"""
    d = np.maximum(np.asarray(dur, np.float64), 1.0)
    return float(np.mean(np.log(d) - mu[np.asarray(ids)])), float(pause_inner / (d.sum() + pause_inner))


def standardise(tau, pi, st):
    return np.array([(tau - st['tau'][0]) / st['tau'][1], (pi - st['pi'][0]) / st['pi'][1]], np.float32)


def tempo_of_item(item, mu, st):
    """item of timing.sequence (position 0 = BOS; pause[k] = pause after position k, so pause[0] leads and pause[-1] trails)"""
    return standardise(*tempo_raw(item['ids'][1:], item['dur'][1:], float(item['pause'][1:-1].sum()), mu), st)


class TimingModel7(TimingModel):
    def __init__(self, vocab_size, d=384, layers=6, heads=6, dropout=0.1):
        super().__init__(vocab_size, d, layers, heads, dropout)
        self.tempo_in = nn.Sequential(nn.Linear(2, d), nn.SiLU(), nn.Linear(d, d)); self.tempo_null = nn.Parameter(torch.randn(d) * 0.02)

    def forward(self, b):
        ids, mask = b['ids'], b['mask']; n = ids.shape[1]; B = len(ids)
        spk = torch.where(b['spk_mask'][:, None], self.spk_in(b['spk'].float()), self.spk_null.expand(B, -1))
        style = torch.where(b['style_mask'][:, None], self.style_in(b['style'].reshape(B, -1).float()), self.style_null.expand(B, -1))
        tm = b.get('tempo_mask')
        tempo = self.tempo_null.expand(B, -1) if tm is None else torch.where(tm[:, None], self.tempo_in(b['tempo'].float()), self.tempo_null.expand(B, -1))
        g = self.cond_norm(spk + style + tempo)
        pos = torch.arange(n, device=ids.device)[:, None] * torch.exp(torch.arange(0, self.d, 2, device=ids.device) * (-math.log(10000.0) / self.d))
        pe = torch.cat([pos.sin(), pos.cos()], -1)
        h = self.phone(ids) + self.final(b['final']) + self.state(b['states'].float()) * (ids != self.vocab_size)[..., None] + pe[None] + g[:, None]
        return self.out(self.encoder(h, src_key_padding_mask=~mask))


class TempoEstimator(nn.Module):
    """normalised log-mel of an utterance (B, T, 80 at 100 Hz, the features of the semantic VAE) -> standardised (tau, pi)"""
    def __init__(self, n_mel=80, d=256):
        super().__init__()
        self.inp = nn.Conv1d(n_mel, d, 5, stride=2, padding=2)
        self.blocks = nn.ModuleList(nn.Sequential(nn.Conv1d(d, d, 5, padding=2 * r, dilation=r), nn.GroupNorm(8, d), nn.SiLU(), nn.Conv1d(d, d, 1)) for r in (1, 2, 4, 8, 1, 2, 4, 8))
        self.out = nn.Sequential(nn.Linear(2 * d, d), nn.SiLU(), nn.Linear(d, 2))

    def forward(self, mel, lengths):
        h = self.inp(mel.transpose(1, 2)); T = h.shape[-1]
        m = (torch.arange(T, device=mel.device)[None] < ((lengths + 1) // 2)[:, None]).float()[:, None]
        for blk in self.blocks:
            h = (h + blk(h * m)) * m
        n = m.sum(-1).clamp_min(1); mean = h.sum(-1) / n; var = ((h - mean[..., None]) ** 2 * m).sum(-1) / n
        return self.out(torch.cat([mean, var.clamp_min(1e-6).sqrt()], -1))


def load_timing(path, device):
    ck = torch.load(path, map_location='cpu', weights_only=True); sd = ck['ema']
    cls = TimingModel7 if 'tempo_null' in sd else TimingModel
    if 'x_in.weight' in sd:                                    # the sampled model (timing_flow.TimingFlow)
        from timing_flow import TimingFlow as cls
    model = cls(sd['phone.weight'].shape[0] - 1, **ck['config']); model.load_state_dict(sd); model.eval().requires_grad_(False)
    return model.to(device), ck['step']


def vocabulary_of(model):
    for v in (vocabulary(), vocabulary_v6(), vocabulary_v7(), vocabulary_v8()):
        if len(v) == model.vocab_size:
            return v
    raise ValueError(f'timing model with {model.vocab_size} symbols')


def load_tempo(path, device):
    ck = torch.load(path, map_location='cpu', weights_only=True); m = TempoEstimator(ck.get('n_mel', 80)); m.load_state_dict(ck['ema']); m.eval().requires_grad_(False)
    return m.to(device)
