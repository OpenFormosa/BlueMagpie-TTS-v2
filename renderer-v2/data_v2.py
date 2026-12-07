"""Training data for the v2 renderer.  Everything is read from caches; no audio is decoded.

Per record: manifest row (phones + MFA alignment) -> 100 Hz controls (vectorised, checked against the library
make_batch by verify_data.py); codec latent (packed latent cache); Barbet states of either the description prompt
(lm/ store, prep_lm.py) or the transcript-only prompt (the goal6 native-token cache); global style vector; CAM++
speaker embedding of the same window or of another window of the same speaker.  Condition dropout is decided here."""
from __future__ import annotations
import json
import os
import sys
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from common import BINDINGS, DATA, N_TRAIN, REPO, Manifest, ro  # noqa: E402

LATENTS = REPO / 'artifacts/full-renderer-EMA45000-gpu4-v1/latent-cache-v1/sealed'
LANG = {'zh-TW': 1, 'nan-TW': 2, 'en': 3}
PART = 20000
SMOKE = bool(os.environ.get('V2_SMOKE'))      # smoke tests before the preprocessing has finished
P_DESC, P_SPK, P_OTHER, MIN_SAME = 0.85, 0.5, 0.5, 0.4


def controls(record, n48, vocabulary):
    """Same values as barbet_speech.training.dataset.make_batch for one record (cell centre on the source clock)."""
    rate = record['original_sample_rate']
    al = record['alignment_intervals']; symbols = record['phones']
    ticks = (n48 + 479) // 480
    start = np.arange(ticks, dtype=np.int64) * 480
    end = np.minimum(start + 480, n48)
    pos = (start + end) * rate + record['start_sample'] * 96000                  # source position x 96000 (exact)
    a0 = np.array([a['start_sample'] for a in al], np.int64); a1 = np.array([a['end_sample'] for a in al], np.int64)
    order = np.argsort(a0, kind='stable')
    k = np.searchsorted(a0[order] * 96000, pos, side='right') - 1
    if (k < 0).any():
        raise ValueError(record['record_id'] + ': control cell before the first aligned phone')
    k = order[k]
    if not (pos < a1[k] * 96000).all() or (len(al) > 1 and (a1[order][:-1] > a0[order][1:]).any()):
        raise ValueError(record['record_id'] + ': alignment must cover each valid control cell once')
    unit = np.array([a['phone_index'] for a in al], np.int64)
    spans = record.get('language_spans') or []
    default = spans[0]['language'] if spans else None
    lang = np.array([LANG[a.get('language', default)] for a in al], np.int64)
    stress = np.array([0 if a.get('stress') is None else int(a['stress']) + 1 for a in al], np.int64)
    phone_id = np.array([vocabulary[s] for s in symbols], np.int64)
    surface = record.get('surface_tones')
    tone = np.zeros(len(symbols), np.int64) if surface is None else np.array([0 if t is None else int(t) + 1 for t in surface], np.int64)
    u = unit[k]
    dur = (a1 - a0)[k].astype(np.float64)
    since = (pos - a0[k] * 96000).astype(np.float64) / 96000.0                   # source samples since the phone start
    left = (a1[k] * 96000 - pos).astype(np.float64) / 96000.0
    scalars = np.zeros((ticks, 8), np.float32)
    scalars[:, 0] = since / dur; scalars[:, 1] = since / rate; scalars[:, 2] = left / rate; scalars[:, 3] = (left / rate) <= .01
    return dict(phones=phone_id[u], languages=lang[k], tones=tone[u], stress=stress[k], scalars=scalars, phone_units=u)


class Latents:
    def __init__(self):
        self.db = ro(LATENTS / 'index.sqlite3')
        self.parts = json.loads((LATENTS / 'LATENTS.json').read_text())['parts']
        self.fds = OrderedDict()

    def get(self, record):
        number, body = self.db.execute('SELECT part, entry FROM entries WHERE record_id=?', (record['record_id'],)).fetchone()
        e = json.loads(body)
        assert e['audio_sha256'] == record['file_sha256'] and e['segment'] == [record['start_sample'], record['end_sample'], record['channel']]
        if number not in self.fds:
            self.fds[number] = os.open((LATENTS / self.parts[number]['path']).resolve() / 'latents.bin', os.O_RDONLY)
            if len(self.fds) > 256:
                os.close(self.fds.popitem(last=False)[1])
        self.fds.move_to_end(number)
        raw = os.pread(self.fds[number], e['nbytes'], e['offset'])
        z = np.frombuffer(raw, np.float32).reshape(e['frames'], 128)
        assert len(raw) == e['nbytes'] and e['frames'] == (e['sample_length'] + 959) // 960
        return z, e['sample_length']


class PlainStates:
    """Barbet states of the transcript-only prompt (goal6 native-token cache), per phone unit."""
    def __init__(self):
        self.bind = ro(BINDINGS / 'index.sqlite3')
        self.root = Path(json.loads((BINDINGS / 'BINDINGS.json').read_text())['native_token_cache'])
        self.glob = ro(self.root / 'index.sqlite3')
        self.parts = OrderedDict()

    def get(self, rid, n_phones):
        idx = json.loads(self.bind.execute('SELECT payload FROM bindings WHERE record_id=?', (rid,)).fetchone()[0])['unit_token_indices']
        pid = self.glob.execute('SELECT part_id FROM records WHERE record_id=?', (rid,)).fetchone()[0]
        if pid not in self.parts:
            p = self.root / 'parts' / f'part-{pid:06d}'
            self.parts[pid] = (ro(p / 'index.sqlite3'), os.open(p / 'records.jsonl', os.O_RDONLY), os.open(p / 'states.bf16', os.O_RDONLY))
            if len(self.parts) > 128:
                db, a, b = self.parts.popitem(last=False)[1]
                db.close(); os.close(a); os.close(b)
        self.parts.move_to_end(pid)
        db, meta_fd, data_fd = self.parts[pid]
        off, ln = db.execute('SELECT metadata_offset,metadata_length FROM records WHERE record_id=?', (rid,)).fetchone()
        e = json.loads(os.pread(meta_fd, ln, off))
        raw = os.pread(data_fd, e['state_byte_length'], e['state_byte_offset'])
        states = np.frombuffer(raw, np.int16).reshape(e['native_prompt_tokens'], 1536)
        assert len(idx) == n_phones and max(idx) < len(states)
        return states[np.asarray(idx)]                                           # int16 view of bfloat16


class DescStates:
    """lm/ store of prep_lm.py: states of the description prompt + global style vectors, by manifest row."""
    def __init__(self):
        self.parts = {}

    def part(self, row):
        a = row - row % PART
        if a not in self.parts:
            d = DATA / 'lm' / f'part-{a:08d}'
            if SMOKE and not (d / 'COMPLETE.json').exists():
                self.parts[a] = (np.zeros((PART, 6), np.int64), None, None, None)
                return self.parts[a], row - a
            assert (d / 'COMPLETE.json').exists(), f'{d} incomplete'
            self.parts[a] = (np.load(d / 'index.npy'), np.load(d / 'units.u16.npy', mmap_mode='r'),
                             np.load(d / 'style.f16.npy', mmap_mode='r'), np.memmap(d / 'states.bf16', np.int16, 'r').reshape(-1, 1536))
        return self.parts[a], row - a

    def has(self, row):
        (index, _, _, _), k = self.part(row)
        return bool(index[k, 0])

    def get(self, row, n_phones):
        (index, units, style, states), k = self.part(row)
        has, tok, K, uo, nu, _ = index[k]
        assert has and nu == n_phones
        return np.asarray(states[tok:tok + K])[np.asarray(units[uo:uo + nu]).astype(np.int64)], np.asarray(style[k], np.float32)


class Speakers:
    def __init__(self):
        self.ready = (DATA / 'spk_emb.f16.npy').exists() or not SMOKE
        if not self.ready:
            return
        self.emb = np.load(DATA / 'spk_emb.f16.npy', mmap_mode='r')
        self.ok = np.load(DATA / 'spk_ok.npy'); self.sid = np.load(DATA / 'spk_id.npy')
        self.order = np.load(DATA / 'spk_order.npy', mmap_mode='r'); self.start = np.load(DATA / 'spk_start.npy')

    def pick(self, row, rng):
        """-> (embedding or None, source: 0 none / 1 same window / 2 another window of the same speaker)"""
        if not self.ready:
            return None, 0
        own = np.asarray(self.emb[row], np.float32) if self.ok[row] else None
        s = self.sid[row]
        if s >= 0 and rng.random() < P_OTHER:
            a, b = self.start[s], self.start[s + 1]
            if b - a >= 2:
                other = int(self.order[rng.integers(a, b)])
                if other != row and self.ok[other]:
                    e = np.asarray(self.emb[other], np.float32)
                    if own is None or float(e @ own) >= MIN_SAME:               # guards against diarisation label errors
                        return e, 2
        return own, (0 if own is None else 1)


class Stores:
    def __init__(self, vocabulary, p_desc=P_DESC, p_spk=P_SPK):
        self.vocabulary, self.p_desc, self.p_spk = vocabulary, p_desc, p_spk
        self.man, self.lat, self.plain, self.desc = Manifest(), Latents(), PlainStates(), DescStates()
        self.spk = Speakers() if p_spk > 0 else None                # p_spk = 0: description-only phase

    def item(self, row, rng):
        p_desc, p_spk = self.p_desc, self.p_spk
        record = self.man[row]
        z, n48 = self.lat.get(record)
        c = controls(record, n48, self.vocabulary)
        n_phones = len(record['phones'])
        use_desc = self.desc.has(row) and rng.random() < p_desc
        if use_desc:
            states, style = self.desc.get(row, n_phones)
        else:
            states, style = self.plain.get(record['record_id'], n_phones), np.zeros((2, 1536), np.float32)
        e, source = self.spk.pick(row, rng) if self.spk is not None else (None, 0)
        if e is None or rng.random() >= p_spk:
            e, source = np.zeros(192, np.float32), 0
        return dict(c, latent=z, states=states, style=style, style_mask=use_desc, spk=e, spk_mask=source > 0, spk_source=source,
                    row=row, record_id=record['record_id'], n48=n48)


def collate(items):
    b = len(items)
    tc = max(len(i['phones']) for i in items); tl = max(len(i['latent']) for i in items); lu = max(len(i['states']) for i in items)
    out = dict(phones=torch.zeros(b, tc, dtype=torch.long), languages=torch.zeros(b, tc, dtype=torch.long), tones=torch.zeros(b, tc, dtype=torch.long),
               stress=torch.zeros(b, tc, dtype=torch.long), phone_units=torch.zeros(b, tc, dtype=torch.long), scalars=torch.zeros(b, tc, 8),
               control_mask=torch.zeros(b, tc, dtype=torch.bool), latent_mask=torch.zeros(b, tl, dtype=torch.bool),
               cached_latent=torch.zeros(b, tl, 128), barbet_states=torch.zeros(b, lu, 1536, dtype=torch.int16),
               barbet_lengths=torch.tensor([len(i['states']) for i in items]),
               style=torch.from_numpy(np.stack([i['style'] for i in items])), style_mask=torch.tensor([bool(i['style_mask']) for i in items]),
               spk=torch.from_numpy(np.stack([i['spk'] for i in items])), spk_mask=torch.tensor([bool(i['spk_mask']) for i in items]),
               rows=torch.tensor([i['row'] for i in items]))
    for j, i in enumerate(items):
        n = len(i['phones'])
        for key in ('phones', 'languages', 'tones', 'stress', 'phone_units'):
            out[key][j, :n] = torch.from_numpy(i[key])
        out['scalars'][j, :n] = torch.from_numpy(i['scalars']); out['control_mask'][j, :n] = True
        m = len(i['latent'])
        out['cached_latent'][j, :m] = torch.from_numpy(i['latent'].copy()); out['latent_mask'][j, :m] = True
        out['barbet_states'][j, :len(i['states'])] = torch.from_numpy(np.ascontiguousarray(i['states']))
    assert tl == (tc + 1) // 2
    out['barbet_states'] = out['barbet_states'].view(torch.bfloat16)
    return out


class StepBatches(torch.utils.data.Dataset):
    """item s = the batch of this rank at global step `first + s` (deterministic in seed, step, rank)."""
    def __init__(self, vocabulary, rank, world, batch, seed, first, total, p_desc=P_DESC, p_spk=P_SPK):
        self.vocabulary, self.rank, self.world, self.batch, self.seed, self.first, self.total = vocabulary, rank, world, batch, seed, first, total
        self.p_desc, self.p_spk = p_desc, p_spk
        self.per_epoch = N_TRAIN // (world * batch)
        self.stores = None; self.epoch = None

    def __len__(self):
        return self.total - self.first

    def rows(self, step):
        epoch, k = divmod(step, self.per_epoch)
        if self.epoch != epoch:
            self.perm = np.random.default_rng([self.seed, epoch]).permutation(N_TRAIN); self.epoch = epoch
        return self.perm[k * self.world * self.batch + self.rank + self.world * np.arange(self.batch)]

    def __getitem__(self, s):
        step = self.first + s
        if self.stores is None:
            torch.set_num_threads(1)
            self.stores = Stores(self.vocabulary, self.p_desc, self.p_spk)
        rng = np.random.default_rng([self.seed, step, self.rank])
        items, skipped = [], 0
        for row in self.rows(step).tolist():
            for attempt in range(4):
                try:
                    items.append(self.stores.item((row + attempt * 7919) % N_TRAIN, rng)); break
                except Exception as exc:                                         # a bad record must not stop a 24-GPU run
                    skipped += 1
                    print(f'[data] step {step} rank {self.rank} row {row} attempt {attempt}: {exc!r}'[:300], flush=True)
            else:
                raise RuntimeError('four consecutive unreadable records')
        out = collate(items); out['skipped'] = skipped; out['step'] = step
        return out
