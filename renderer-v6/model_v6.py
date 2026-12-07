"""v6 renderer = v4d + English phones.  The score encoder's phone embedding grows from 140 to 140 + 39 rows ('en_' + ARPAbet); a new
row starts as the embedding of the Mandarin phone the aligner used as its proxy (english.PROXY), the English language row as a copy
of the Mandarin one, so the warm start already says something close for every English phone.
v6c (stress=True, or a checkpoint that already has them): 15 more rows for the vowels with primary lexical stress (english_stress),
each starting as a copy of its unstressed vowel, so the warm start renders exactly what the checkpoint did.
v6f (enable_rec, or a checkpoint that has `flow.rec_in.*`): the recording condition of the target clip is a global input of its own
(REC_COLS, measured by rec_cond.py), so the speaker embedding no longer has to carry the room / microphone / noise.  Its last layer
starts at zero and a condition without `rec` leaves it out, so every older checkpoint and caller runs unchanged.
Taiwanese (units=K, or a checkpoint that has the rows): K more phone rows for sound units (nan/units.py), language row 2 (nan-TW)."""
from dataclasses import dataclass, fields
import sys
from pathlib import Path

import torch
from torch import nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / 'renderer-v5')); sys.path.insert(0, str(HERE.parent / 'renderer-v4'))
from english import PROXY, SYMBOLS, VOWELS  # noqa: E402
from english_stress import STRESS_SYMBOLS  # noqa: E402
from model_v4 import V2_INIT, build_system_v4, conditions_v2, load_semvae, sample, trainable_state  # noqa: E402,F401
from model_v4d import FlowV4d, enable_known  # noqa: E402


REC_COLS = ['utmos', 'sig', 'bak', 'ovrl', 'floor', 'b4_8', 'b6_8',                       # the recording (rec_cond.py feats / utmos)
            'f0_med', 'f0_sd', 'f0_final', 'f0_slope', 'peak_sd', 'e_sd', 'hnr',             # the delivery: pitch level / movement / final fall, dynamics, voice (rec_cond.py style)
            'bgm', 'happy', 'angry']                                                    # SenseVoiceSmall (emo_tag.py): background music, two emotion probabilities


class FlowV6f(FlowV4d):
    """global condition = speaker + style + measured condition of the clip (recording and delivery); rec [B, n] raw values, rec_mask [B, n] bool (False = not specified)"""
    def global_condition(self, conditions, b, dtype):
        spk = self.spk_null.to(dtype).expand(b, -1)
        if getattr(conditions, 'speaker', None) is not None:
            e = self.spk_in(conditions.speaker.to(dtype)); m = conditions.speaker_mask
            spk = e if m is None else torch.where(m[:, None], e, spk)
        style = self.style_null.to(dtype).expand(b, -1)
        if getattr(conditions, 'style', None) is not None:
            e = self.style_in(conditions.style.reshape(b, -1).float()).to(dtype); m = conditions.style_mask
            style = e if m is None else torch.where(m[:, None], e, style)
        g = spk + style
        rec = getattr(conditions, 'rec', None)
        if rec is not None:
            m = conditions.rec_mask.to(dtype); z = ((rec.float() - self.rec_mean) / self.rec_sd).clamp(-3, 3).nan_to_num(0.0).to(dtype) * m
            g = g + self.rec_in(torch.cat([z, m], -1)) * m.amax(-1, keepdim=True)
        return self.cond_norm(g.float()).to(dtype)


def enable_rec(system, mean=None, sd=None):
    """switch the flow to FlowV6f; a new input layer whose output starts at zero (mean / sd: per column of REC_COLS, from data/<name>.rec.json)"""
    flow = system.flow; w = flow.input.out_features; n = len(mean) if mean is not None else len(REC_COLS); dev = flow.input.weight.device
    flow.rec_in = nn.Sequential(nn.Linear(2 * n, w), nn.SiLU(), nn.Linear(w, w)).to(dev)
    nn.init.zeros_(flow.rec_in[2].weight); nn.init.zeros_(flow.rec_in[2].bias)
    flow.register_buffer('rec_mean', torch.as_tensor(mean if mean is not None else [0.0] * n, dtype=torch.float32, device=dev))
    flow.register_buffer('rec_sd', torch.as_tensor(sd if sd is not None else [1.0] * n, dtype=torch.float32, device=dev))
    flow.__class__ = FlowV6f
    return system


def with_rec(cond, rec, rec_mask):
    """the same conditions + the recording condition (rec [B, n] raw values, rec_mask [B, n] bool)"""
    base = type(cond)
    if not hasattr(base, 'rec'):
        base = _REC.setdefault(base, dataclass(frozen=True)(type(base.__name__ + 'Rec', (base,), {'__annotations__': {'rec': object, 'rec_mask': object}, 'rec': None, 'rec_mask': None})))
    return base(**{f.name: getattr(cond, f.name) for f in fields(cond) if f.name not in ('rec', 'rec_mask')}, rec=rec, rec_mask=rec_mask)


_REC = {}
REC_KEYS = ('flow.rec_in.', 'flow.rec_mean', 'flow.rec_sd')


def vocabulary_v6(vocab, stress=False, units=0):
    """units > 0 (always with stress): that many more symbols 'nan_u000' ... for the sound units of Taiwanese (nan/units.py)"""
    return {**vocab, **{s: len(vocab) + k for k, s in enumerate(SYMBOLS + (STRESS_SYMBOLS if stress or units else []) + [f'nan_u{k:03d}' for k in range(units)])}}


def build_system_v6(state, device='cpu', stress=False, units=0):
    """state: a v4c / v4d checkpoint dict (140 phones: extended here), a v6 one (179) or a v6c one (194) -> (system, meta, extended vocabulary)"""
    rec = {k: v for k, v in state.items() if k.startswith(REC_KEYS)}
    if rec:
        state = {k: v for k, v in state.items() if k not in rec}
    old = state['score.phone.weight'].shape[0]; stress = stress or old > 140 + len(SYMBOLS)
    base = 140 + len(SYMBOLS) + len(STRESS_SYMBOLS); had = max(0, old - base); units = max(units, had); stress = stress or units > 0      # a checkpoint with unit rows keeps them (and may get more)
    small = dict(state, **{'score.phone.weight': state['score.phone.weight'][:140]}) if old != 140 else state
    system, meta, _ = build_system_v4(V2_INIT, small, 'cpu'); enable_known(system)
    vocab = meta['phone_vocabulary']; ext = vocabulary_v6(vocab, stress, units); w = system.score.phone.weight.data
    new = nn.Embedding(len(ext), w.shape[1]); new.weight.data[:140] = w
    if old == 140:
        for s in SYMBOLS:
            p = PROXY[s[3:]]; rows = [vocab[x] for x in vocab if (x == p or (s[3:] in VOWELS and x.rstrip('˥˦˧˨˩') == p and x != p))]
            new.weight.data[ext[s]] = w[rows].mean(0)
        system.score.language.weight.data[3] = system.score.language.weight.data[1]
    else:
        new.weight.data[:old] = state['score.phone.weight']
    if stress and old <= 140 + len(SYMBOLS):
        for s in STRESS_SYMBOLS:
            new.weight.data[ext[s]] = new.weight.data[ext[s[:-1]]]
    if units and not had:                                     # new unit rows: random around the mean phone; the Taiwanese language row starts as the Mandarin one
        g = torch.Generator().manual_seed(0); n0 = len(ext) - units
        new.weight.data[n0:] = new.weight.data[:n0].mean(0, keepdim=True) + 0.5 * new.weight.data[:n0].std() * torch.randn(units, w.shape[1], generator=g)
        system.score.language.weight.data[2] = system.score.language.weight.data[1]
    elif units > had:                                          # more unit rows than the checkpoint has (500 units for Mandarin / English after the 200 Taiwanese ones, units_cs.py)
        g = torch.Generator().manual_seed(1); n0 = len(ext) - (units - had); u0 = new.weight.data[n0 - had:n0]
        new.weight.data[n0:] = u0.mean(0, keepdim=True) + 0.5 * u0.std() * torch.randn(units - had, w.shape[1], generator=g)
    system.score.phone = new
    for name, module in system.named_children():
        module.requires_grad_(name in ('score', 'microtiming', 'bridge', 'flow'))
    for name, p in system.named_parameters():
        if name.startswith(('flow.identity.', 'flow.history.')):
            p.requires_grad_(False)
    if rec:
        enable_rec(system, [0.0] * len(rec['flow.rec_mean'])); missing, unexpected = system.load_state_dict(rec, strict=False); assert not unexpected
    return system.to(device), meta, ext
