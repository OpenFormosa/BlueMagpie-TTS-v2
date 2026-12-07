"""Timing model of real inference: text + voice conditions -> phone durations and pauses (training has MFA timing, inference has none).

Sequence = [BOS] + the spoken phones of the utterance (no <silence> units).  Per position the model predicts
    log duration of the phone (10 ms ticks)            -- not for BOS
    pause after it: presence logit and log duration     -- BOS: the leading silence
Inputs per position: phone id, the Barbet state of the token the phone is bound to (same binding as the renderer), whether the
next phone is bound to another token (word end);  global: the description style vector and the CAM++ speaker embedding,
each optional (learned nulls) -- the same conditions and dropout as the renderer, so every condition combination is trained.
Bidirectional transformer; deterministic at inference (median regression), which is what keeps the rhythm stable."""
import json, math, os, sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'renderer-v2'))
from common import N_TRAIN, OLD_RUN, Manifest  # noqa: E402
from data_v2 import DescStates, PlainStates, Speakers  # noqa: E402

SIL = '<silence>'


def vocabulary():
    return json.loads((OLD_RUN / 'model_config.json').read_text())['phone_vocabulary']


def sequence(phones, dur, token, states, vocab):
    """MFA units (silences included) -> BOS + spoken phones.  dur in ticks, token = bound token index per unit."""
    ids, tok, st, d, p = [len(vocab)], [-1], [np.zeros(1536, np.int16)], [0.0], [0.0]
    for u, s in enumerate(phones):
        if s == SIL:
            p[-1] += dur[u]
        else:
            ids.append(vocab[s]); tok.append(int(token[u])); st.append(states[u]); d.append(max(float(dur[u]), 1.0)); p.append(0.0)
    if len(ids) < 2:
        raise ValueError('no spoken phone')
    tok = np.array(tok)
    final = np.ones(len(ids), np.int64); final[1:-1] = tok[1:-1] != tok[2:]
    return dict(ids=np.array(ids), final=final, states=np.stack(st), dur=np.array(d, np.float32), pause=np.array(p, np.float32))


class PlainStates2(PlainStates):
    def get(self, rid, n_phones):
        idx = json.loads(self.bind.execute('SELECT payload FROM bindings WHERE record_id=?', (rid,)).fetchone()[0])['unit_token_indices']
        return super().get(rid, n_phones), np.asarray(idx)


class DescStates2(DescStates):
    """bounded number of open parts (each holds 3 file descriptors; the nodes allow 131072 open files system-wide)"""
    def part(self, row):
        out = super().part(row)
        while len(self.parts) > 120:
            self.parts.pop(next(iter(self.parts)))
        return out


class Stores:
    def __init__(self, p_desc=0.85, p_spk=0.5):
        self.vocab, self.p_desc, self.p_spk = vocabulary(), p_desc, p_spk
        self.man, self.plain, self.desc, self.spk = Manifest(), PlainStates2(), DescStates2(), Speakers()

    def item(self, row, rng):
        r = self.man[row]; phones = r['phones']; n = len(phones)
        if self.desc.has(row) and rng.random() < self.p_desc:
            (index, units, style, states), k = self.desc.part(row)
            _, tok, K, uo, nu, _ = index[k]
            assert nu == n
            token = np.asarray(units[uo:uo + nu]).astype(np.int64)
            st, sty, has = np.asarray(states[tok:tok + K])[token], np.asarray(style[k], np.float32), True
        else:
            (st, token), sty, has = self.plain.get(r['record_id'], n), np.zeros((2, 1536), np.float32), False
        dur = np.zeros(n); s0, s1, rate = r['start_sample'], r['end_sample'], r['original_sample_rate']
        for a in r['alignment_intervals']:
            dur[a['phone_index']] += max(0, min(a['end_sample'], s1) - max(a['start_sample'], s0)) * 100.0 / rate
        e, source = self.spk.pick(row, rng)
        if e is None or rng.random() >= self.p_spk:
            e, source = np.zeros(192, np.float32), 0
        return dict(sequence(phones, dur, token, st, self.vocab), style=sty, style_mask=has, spk=e, spk_mask=source > 0)


def collate(items):
    b, n = len(items), max(len(i['ids']) for i in items)
    out = dict(ids=torch.zeros(b, n, dtype=torch.long), final=torch.zeros(b, n, dtype=torch.long), mask=torch.zeros(b, n, dtype=torch.bool),
               states=torch.zeros(b, n, 1536, dtype=torch.int16), dur=torch.ones(b, n), pause=torch.zeros(b, n),
               style=torch.from_numpy(np.stack([i['style'] for i in items])), style_mask=torch.tensor([bool(i['style_mask']) for i in items]),
               spk=torch.from_numpy(np.stack([i['spk'] for i in items])), spk_mask=torch.tensor([bool(i['spk_mask']) for i in items]))
    for j, i in enumerate(items):
        k = len(i['ids'])
        out['mask'][j, :k] = True
        for key in ('ids', 'final', 'dur', 'pause'):
            out[key][j, :k] = torch.from_numpy(i[key])
        out['states'][j, :k] = torch.from_numpy(np.ascontiguousarray(i['states']))
    out['states'] = out['states'].view(torch.bfloat16)
    return out


class StepBatches(torch.utils.data.Dataset):
    """item s = the batch of this rank at global step first + s (deterministic in seed, step, rank)."""
    def __init__(self, rank, world, batch, seed, first, total, p_desc=0.85, p_spk=0.5):
        self.rank, self.world, self.batch, self.seed, self.first, self.total, self.p = rank, world, batch, seed, first, total, (p_desc, p_spk)
        self.per_epoch = N_TRAIN // (world * batch); self.stores = None; self.epoch = None

    def __len__(self):
        return self.total - self.first

    def __getitem__(self, s):
        step = self.first + s
        if self.stores is None:
            torch.set_num_threads(1); self.stores = Stores(*self.p)
        epoch, k = divmod(step, self.per_epoch)
        if self.epoch != epoch:
            self.perm = np.random.default_rng([self.seed, epoch]).permutation(N_TRAIN); self.epoch = epoch
        rows = self.perm[k * self.world * self.batch + self.rank + self.world * np.arange(self.batch)]
        rng = np.random.default_rng([self.seed, step, self.rank]); items = []
        for row in rows.tolist():
            for attempt in range(4):
                try:
                    items.append(self.stores.item((row + attempt * 7919) % N_TRAIN, rng)); break
                except Exception as exc:
                    print(f'[data] step {step} rank {self.rank} row {row}: {exc!r}'[:200], flush=True)
        out = collate(items); out['step'] = step
        return out


class TimingModel(nn.Module):
    def __init__(self, vocab_size, d=384, layers=6, heads=6, dropout=0.1):
        super().__init__()
        self.vocab_size, self.d = vocab_size, d
        self.phone = nn.Embedding(vocab_size + 1, d); self.final = nn.Embedding(2, d)
        self.state = nn.Sequential(nn.LayerNorm(1536), nn.Linear(1536, d))
        self.spk_in = nn.Sequential(nn.Linear(192, d), nn.SiLU(), nn.Linear(d, d))
        self.style_in = nn.Sequential(nn.LayerNorm(3072), nn.Linear(3072, d), nn.SiLU(), nn.Linear(d, d))
        self.spk_null = nn.Parameter(torch.randn(d) * 0.02); self.style_null = nn.Parameter(torch.randn(d) * 0.02)
        self.cond_norm = nn.LayerNorm(d)
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout, activation='gelu', batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 3))

    def forward(self, b):
        ids, mask = b['ids'], b['mask']; n = ids.shape[1]
        spk = torch.where(b['spk_mask'][:, None], self.spk_in(b['spk'].float()), self.spk_null.expand(len(ids), -1))
        style = torch.where(b['style_mask'][:, None], self.style_in(b['style'].reshape(len(ids), -1).float()), self.style_null.expand(len(ids), -1))
        g = self.cond_norm(spk + style)
        pos = torch.arange(n, device=ids.device)[:, None] * torch.exp(torch.arange(0, self.d, 2, device=ids.device) * (-math.log(10000.0) / self.d))
        pe = torch.cat([pos.sin(), pos.cos()], -1)
        h = self.phone(ids) + self.final(b['final']) + self.state(b['states'].float()) * (ids != self.vocab_size)[..., None] + pe[None] + g[:, None]
        return self.out(self.encoder(h, src_key_padding_mask=~mask))                # [..., 0] log dur, [..., 1] pause logit, [..., 2] log pause

    def loss(self, b):
        o = self(b).float(); mask = b['mask']
        spoken = mask & (b['ids'] != self.vocab_size); has = (b['pause'] > 0) & mask
        ld = (F.l1_loss(o[..., 0], b['dur'].clamp_min(1).log(), reduction='none') * spoken).sum() / spoken.sum()
        lb = (F.binary_cross_entropy_with_logits(o[..., 1], has.float(), reduction='none') * mask).sum() / mask.sum()
        lp = (F.l1_loss(o[..., 2], b['pause'].clamp_min(1).log(), reduction='none') * has).sum() / has.sum().clamp_min(1)
        return ld + lb + lp, dict(dur=ld.detach(), bce=lb.detach(), pause=lp.detach())

    @torch.no_grad()
    def plan(self, b, rate=1.0, threshold=0.5, edge=(5, 30)):
        """-> integer ticks per position: phone durations [B,N] (0 for BOS) and pauses [B,N].
        rate > 1 = faster.  Leading and trailing silence are clamped to `edge` ticks (training windows start/end arbitrarily)."""
        o = self(b).float()
        dur = (o[..., 0].exp() / rate).round().clamp(2, 80).long() * (b['ids'] != self.vocab_size)
        pause = torch.where(o[..., 1].sigmoid() > threshold, (o[..., 2].exp() / rate).round().clamp(3, 150), torch.zeros_like(o[..., 2])).long()
        last = b['mask'].sum(1) - 1; r = torch.arange(len(last), device=last.device)
        pause[:, 0] = pause[:, 0].clamp(*edge); pause[r, last] = pause[r, last].clamp(*edge)
        return dur * b['mask'], pause * b['mask']


def load_timing(path, device):
    ck = torch.load(path, map_location='cpu', weights_only=True)
    model = TimingModel(ck['ema']['phone.weight'].shape[0] - 1, **ck['config']); model.load_state_dict(ck['ema']); model.eval().requires_grad_(False)
    return model.to(device), ck['step']
