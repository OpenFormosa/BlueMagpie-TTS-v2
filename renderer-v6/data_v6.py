"""Training data of the v6 renderer: every batch mixes the Mandarin data of data_v4c (cached codec latents, cached Barbet states)
with code-switch records (data/cs_train.jsonl from prep_cs.py).  A code-switch item carries its waveform and the token ids of its
prompt; the latent target and the Barbet states of those items are computed on the GPU in the training step (train_v6.py)."""
import json, os, sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / 'renderer-v5')); sys.path.insert(0, str(HERE.parent / 'renderer-v2'))
import data_v4c  # noqa: E402
from common import AUDIO_ROOT, N_TRAIN, RELEASE  # noqa: E402
from data_v2 import controls  # noqa: E402
from english import VOWELS  # noqa: E402
from english_stress import StressLexicon, restress  # noqa: E402
N_REC = 17                                                   # len(model_v6.REC_COLS)
from prosody import SIL, phone_stats, syllabify, vowel_set  # noqa: E402
from anchor import anchor_bounds  # noqa: E402


class CSStore:
    def __init__(self, vocab, p_desc, p_spk, name='cs_train', boost=0.0, p_other=0.0, rec=False, anchor=False):
        from jinja2 import Environment, StrictUndefined
        from tokenizers import Tokenizer
        self.vocab, self.p_desc, self.p_spk = vocab, p_desc, p_spk; self.anchor = anchor      # anchor.py: only the edges of characters / English words are given
        self.off = np.load(HERE / 'data' / f'{name}.offsets.npy'); self.fd = os.open(HERE / 'data' / f'{name}.jsonl', os.O_RDONLY)
        self.spk = np.load(HERE / 'data' / f'{name}.spk.f16.npy', mmap_mode='r')
        # v6f: the embedding of another clip of the same speaker with probability p_other (rec_cond.py spk), the recording condition of the clip itself
        self.p_other = p_other; self.rec = np.load(HERE / 'data' / f'{name}.rec.f32.npy', mmap_mode='r') if rec else None
        if p_other > 0:
            self.sid = np.load(HERE / 'data' / f'{name}.sid.npy'); self.order = np.load(HERE / 'data' / f'{name}.sid_order.npy', mmap_mode='r')
            self.start = np.load(HERE / 'data' / f'{name}.sid_start.npy'); self.ok = np.load(HERE / 'data' / f'{name}.spk_ok.npy')
        # boost > 0: a record is drawn with probability proportional to 1 + boost x (share of its duration that is English), merge_v2.py
        self.cum = np.cumsum(1.0 + boost * np.load(HERE / 'data' / f'{name}.en.f32.npy').astype(np.float64)) if boost > 0 else None
        rows = HERE / 'data' / f'{name}.rows.npy'                 # optional: only these rows are drawn (rebuild_table.py: the rows with hybrid labels; the control table lists the same rows)
        if rows.exists():
            w = np.zeros(len(self.off) - 1); only = np.load(rows); w[only] = 1.0 + (boost * np.load(HERE / 'data' / f'{name}.en.f32.npy').astype(np.float64)[only] if boost > 0 else 0.0); self.cum = np.cumsum(w)
        self.vowels = vowel_set([s for s in vocab if not s.startswith('en_')]) | {'en_' + v for v in VOWELS} | {'en_' + v + '1' for v in VOWELS}; self.stats = phone_stats()
        sys.path.insert(0, str(HERE.parent / 'nan'))
        from tl_phones import ROW as TL_ROW, ROW_S as TL_ROW_S      # Taiwanese phone rows: their vowels and syllabic nasals are nuclei too (ROW_S: the same inside a word, sandhi tone)
        self.vowels |= {row for sym, row in TL_ROW.items() if sym[-1].isdigit()} | set(TL_ROW_S.values())
        self.lex = StressLexicon() if 'en_AA1' in vocab else None      # v6c vocabulary: the stressed vowels are put into the aligned phones (english_stress.restress)
        self.tok = Tokenizer.from_file(str(Path(RELEASE) / 'tokenizer.json'))
        self.tmpl = Environment(undefined=StrictUndefined).from_string((Path(RELEASE) / 'chat_template.jinja').read_text())

    def __len__(self):
        return len(self.off) - 1

    def draw(self, rng):
        if self.cum is None:
            return int(rng.integers(len(self)))
        return min(int(np.searchsorted(self.cum, rng.random() * self.cum[-1], side='right')), len(self) - 1)

    def row(self, i):
        r = json.loads(os.pread(self.fd, int(self.off[i + 1] - self.off[i]), int(self.off[i])))
        return restress(r, self.lex)[0] if self.lex else r

    def ids(self, messages):
        return self.tok.encode(self.tmpl.render(messages=messages, add_generation_prompt=True, bos_token='<s>', eos_token='</s>'), add_special_tokens=False).ids

    def item(self, i, rng):
        r = self.row(i); ph = r['phones']
        y, sr = sf.read(AUDIO_ROOT / r['audio'], dtype='float32'); n = len(y)
        assert sr == 16000 and n == r['samples']
        rec = dict(record_id=r['record_id'], original_sample_rate=16000, start_sample=0, phones=ph, language_spans=None, surface_tones=None,
                   alignment_intervals=[dict(start_sample=s, end_sample=e, phone_index=k, language='en' if p.startswith('en_') else 'nan-TW' if p.startswith('nan_u') else 'zh-TW') for k, (p, (s, e)) in enumerate(zip(ph, r['intervals']))])      # nan_u: Taiwanese phone rows (nan/phone_table.py)
        c = controls(rec, 3 * n, self.vocab); u = c['phone_units']; ua = u      # u: the aligned phone of every cell (prominence labels come from the audio there)
        if self.anchor:
            s_, e_ = anchor_bounds(ph, [x[0] for x in r['intervals']], [x[1] for x in r['intervals']], r['tokens'], self.vowels, self.anchor != 'zh')
            c = controls(dict(rec, alignment_intervals=[dict(x, start_sample=int(a), end_sample=int(b)) for x, a, b in zip(rec['alignment_intervals'], s_, e_)]), 3 * n, self.vocab)
            ua = c['phone_units']
        syl = np.asarray(r['syl_idx'], np.int64) if 'syl_idx' in r else syllabify(ph, self.vowels); dur = np.bincount(u, minlength=len(ph)).astype(np.float64); st = lambda p: self.stats.get(p, (1.8, 0.5))
        z = np.array([0.0 if p == SIL else (np.log(max(d, 1.0)) - st(p)[0]) / max(st(p)[1], 0.2) for p, d in zip(ph, dur)]); res = np.zeros(len(ph), np.float32)
        for s in range(int(syl.max()) + 1):
            res[syl == s] = z[syl == s].mean()
        iu = self.ids([{'role': 'user', 'content': r['text']}]); ids, shift = iu, 0
        assert len(iu) == r['n_tokens']
        use_desc = bool(r.get('desc')) and rng.random() < self.p_desc
        if use_desc:
            ids = self.ids([{'role': 'system', 'content': r['desc']}, {'role': 'user', 'content': r['text']}]); shift = len(ids) - len(iu)
            assert ids[shift + 1:] == iu[1:]
        has = r.get('has_spk', True); e = np.asarray(self.spk[i], np.float32) if has else None      # prep_part.py FAST: no embedding for this record
        if self.p_other > 0 and self.sid[i] >= 0 and rng.random() < self.p_other:
            a, b = self.start[self.sid[i]], self.start[self.sid[i] + 1]
            if b - a >= 2:
                j = int(self.order[rng.integers(a, b)])
                if j != i and self.ok[j]:
                    o = np.asarray(self.spk[j], np.float32)
                    if e is None or float(o @ e) >= 0.4:                   # guards against diarisation label errors (data_v2.MIN_SAME)
                        e, has = o, True
        use_spk = has and rng.random() < self.p_spk
        q = np.asarray(self.rec[i], np.float32) if self.rec is not None else np.full(N_REC, np.nan, np.float32)
        return dict(c, cs=True, wave=y, frames=(3 * n + 959) // 960, ids=np.array(ids), unit_idx=np.array(r['tokens']) + shift, shift=shift, style_mask=use_desc,
                    spk=e if use_spk else np.zeros(192, np.float32), spk_mask=use_spk, rec=np.nan_to_num(q), rec_mask=np.isfinite(q),
                    syl=syl[u], vowel=np.array([p in self.vowels for p in ph])[u], dres=res[u], syl_a=syl[ua])


class UnitStore:
    """Rows of the code-switch table as UNIT rows (item 5): the 'phones' are the runs of the row's sound units (units_cs.py, symbols
    'nan_u<base + unit>', language id of sound units), everything else is the row's own item (CSStore.item: waveform, prompt, description,
    speaker, recording condition, prominence labels on the aligned syllables).  A unit is bound to the prompt token of the phone that the
    forced alignment has at its centre.  No phone identity and no phone boundary reaches the model on these rows."""
    def __init__(self, cs, name, K, base=200):
        self.cs, self.K, self.base = cs, K, base; d = HERE / 'data'
        self.rows = np.load(d / f'{name}.units{K}.rows.npy'); self.off = np.load(d / f'{name}.units{K}.off.npy'); self.u = np.load(d / f'{name}.units{K}.u16.npy', mmap_mode='r')
        self.valid = np.flatnonzero(np.diff(self.off) > 0)

    def draw(self, rng):
        return int(self.valid[rng.integers(len(self.valid))])

    def item(self, j, rng, row=None):
        it = self.cs.item(int(self.rows[j]), rng); n = len(it['wave']); F = it['frames']; u = np.asarray(self.u[self.off[j]:self.off[j + 1]], np.int64)
        assert 0 <= F - len(u) <= 1, (F, len(u)); u = np.concatenate([u, u[-1:]])[:F]
        return dict(it, **unit_controls(u, n, self.base, self.cs.vocab, self.cs.row(int(self.rows[j])) if row is None else row, it['shift']), syl_a=it['syl'])


def unit_controls(u, n, base, vocab, r, shift):
    """per-frame units u (20 ms) of a clip of n samples -> control inputs of the unit runs and the prompt token of every run (r: the table row)"""
    F = len(u); cut = np.flatnonzero(np.diff(u)) + 1; first = np.concatenate([[0], cut]); last = np.concatenate([cut, [F]]); start = first * 320; end = np.minimum(last * 320, n)
    ph = [f'nan_u{base + int(x):03d}' for x in u[first]]
    rec = dict(record_id=r['record_id'], original_sample_rate=16000, start_sample=0, phones=ph, language_spans=None, surface_tones=None,
               alignment_intervals=[dict(start_sample=int(s), end_sample=int(e), phone_index=k, language='nan-TW') for k, (s, e) in enumerate(zip(start, end))])
    c = controls(rec, 3 * n, vocab); s0 = np.array([a for a, _ in r['intervals']]); centre = (start + end) // 2
    return dict(c, unit_idx=np.array(r['tokens'])[np.clip(np.searchsorted(s0, centre, side='right') - 1, 0, len(s0) - 1)] + shift)


def anchor_man(stores, out, vocabulary):
    """a Mandarin item of data_v4c.Stores with the control inputs of anchor.py (syl / vowel / dres stay on the aligned cells)"""
    rec = stores.man[out['row']]; al = rec['alignment_intervals']; ph = rec['phones']; order = sorted(range(len(al)), key=lambda i: al[i]['start_sample'])
    s_, e_ = anchor_bounds([ph[al[i]['phone_index']] for i in order], [al[i]['start_sample'] for i in order], [al[i]['end_sample'] for i in order], None, stores.vowels); al2 = list(al)
    for j, i in enumerate(order):
        al2[i] = dict(al[i], start_sample=int(s_[j]), end_sample=int(e_[j]))
    c = controls(dict(rec, alignment_intervals=al2), out['n48'], vocabulary)
    return dict(out, **c, syl_a=syllabify(ph, stores.vowels)[c['phone_units']])


def collate(items):
    b = len(items); cs = [j for j, i in enumerate(items) if i.get('cs')]
    tc = max(len(i['phones']) for i in items); tl = (tc + 1) // 2
    lu = max(len(i['unit_idx']) if i.get('cs') else len(i['states']) for i in items)
    out = dict(phones=torch.zeros(b, tc, dtype=torch.long), languages=torch.zeros(b, tc, dtype=torch.long), tones=torch.zeros(b, tc, dtype=torch.long),
               stress=torch.zeros(b, tc, dtype=torch.long), phone_units=torch.zeros(b, tc, dtype=torch.long), scalars=torch.zeros(b, tc, 8),
               control_mask=torch.zeros(b, tc, dtype=torch.bool), latent_mask=torch.zeros(b, tl, dtype=torch.bool), cached_latent=torch.zeros(b, tl, 128),
               barbet_states=torch.zeros(b, lu, 1536, dtype=torch.int16), barbet_lengths=torch.zeros(b, dtype=torch.long),
               style=torch.zeros(b, 2, 1536), style_mask=torch.tensor([bool(i['style_mask']) for i in items]),
               spk=torch.from_numpy(np.stack([i['spk'] for i in items])), spk_mask=torch.tensor([bool(i['spk_mask']) for i in items]),
               rec=torch.from_numpy(np.stack([i.get('rec', np.zeros(N_REC, np.float32)) for i in items])),
               rec_mask=torch.from_numpy(np.stack([i.get('rec_mask', np.zeros(N_REC, bool)) for i in items])),
               syl=torch.full((b, tc), -1, dtype=torch.long), vowel=torch.zeros(b, tc, dtype=torch.bool), dres=torch.zeros(b, tc), syl_a=torch.full((b, tc), -1, dtype=torch.long),
               cs_rows=torch.tensor(cs, dtype=torch.long), wave=torch.zeros(len(cs), tl * 320),
               lm_ids=torch.zeros(len(cs), max([len(items[j]['ids']) for j in cs], default=1), dtype=torch.long), lm_len=torch.zeros(len(cs), dtype=torch.long),
               lm_unit=torch.zeros(len(cs), lu, dtype=torch.long), lm_shift=torch.zeros(len(cs), dtype=torch.long))
    for j, i in enumerate(items):
        n = len(i['phones'])
        for key in ('phones', 'languages', 'tones', 'stress', 'phone_units', 'syl', 'vowel', 'dres'):
            out[key][j, :n] = torch.from_numpy(i[key])
        out['scalars'][j, :n] = torch.from_numpy(i['scalars']); out['control_mask'][j, :n] = True; out['syl_a'][j, :n] = torch.from_numpy(i.get('syl_a', i['syl']))
        if i.get('cs'):
            k = cs.index(j); m = i['frames']; assert m == (n + 1) // 2
            out['latent_mask'][j, :m] = True; out['wave'][k, :len(i['wave'])] = torch.from_numpy(i['wave'])
            out['lm_ids'][k, :len(i['ids'])] = torch.from_numpy(i['ids']); out['lm_len'][k] = len(i['ids']); out['lm_shift'][k] = i['shift']
            out['lm_unit'][k, :len(i['unit_idx'])] = torch.from_numpy(i['unit_idx']); out['barbet_lengths'][j] = len(i['unit_idx'])
        else:
            m = len(i['latent']); out['cached_latent'][j, :m] = torch.from_numpy(i['latent'].copy()); out['latent_mask'][j, :m] = True
            out['barbet_states'][j, :len(i['states'])] = torch.from_numpy(np.ascontiguousarray(i['states'])); out['barbet_lengths'][j] = len(i['states'])
            out['style'][j] = torch.from_numpy(i['style'])
    out['barbet_states'] = out['barbet_states'].view(torch.bfloat16)
    return out


class StepBatches(data_v4c.StepBatches):
    """item s = the batch of this rank at global step first + s: (batch - n_cs) Mandarin records + n_cs code-switch records"""
    def __init__(self, vocabulary, vocabulary_ext, rank, world, batch, seed, first, total, p_desc, p_spk, n_cs, cs_name='cs_train', cs_boost=0.0, p_other=0.0, rec=False, n_nan=0, nan_units=0, nan_labels=False, anchor=False, n_unit=0, cs_units=0):
        super().__init__(vocabulary, rank, world, batch, seed, first, total, p_desc, p_spk)
        self.ext, self.n_cs, self.cs = vocabulary_ext, n_cs, None; self.cs_name = cs_name; self.cs_boost = cs_boost; self.p_other = p_other; self.rec = rec
        self.nan_labels = nan_labels; self.anchor = anchor; self.n_unit, self.cs_units, self.unit = n_unit, cs_units, None      # unit rows of the code-switch table (UnitStore)
        self.more = []                                           # further tables of the code-switch format: [[name, rows per GPU batch, store]] (train_v6.py --more), set after construction
        self.cs2_name, self.n_cs2, self.cs2 = None, 0, None                                                          # a second table of the code-switch format (Taiwanese phone rows): set after construction
        self.n_nan, self.nan_units, self.nan = n_nan, nan_units, None                   # Taiwanese utterances per GPU batch (nan/data_nan.NanStore), taken from the Mandarin share

    def __getitem__(self, s):
        step = self.first + s
        if self.stores is None:
            torch.set_num_threads(1)
            n_base = self.batch - self.n_cs - self.n_nan - self.n_unit - self.n_cs2 - sum(m[1] for m in self.more)      # rows of the base corpus per batch (0 when fine-tuning on your own tables)
            self.stores = data_v4c.Stores(self.vocabulary, self.p_desc, self.p_spk) if n_base > 0 else False
            self.cs = CSStore(self.ext, self.p_desc, self.p_spk, self.cs_name, self.cs_boost, self.p_other, self.rec, self.anchor) if (self.n_cs or self.n_unit) else None      # anchor: False | True | 'zh' (English phones keep their aligned boundaries)
        rng = np.random.default_rng([self.seed, step, self.rank]); items, skipped = [], 0
        if self.n_nan and self.nan is None:
            sys.path.insert(0, str(HERE.parent / 'nan'))
            from data_nan import NanStore
            self.nan = NanStore(self.ext, self.p_spk, self.nan_units, labels=self.nan_labels, rec=self.rec)
        if self.n_unit and self.unit is None:
            self.unit = UnitStore(self.cs, self.cs_name, self.cs_units, self.nan_units)
        if self.n_cs2 and self.cs2 is None:
            self.cs2 = CSStore(self.ext, self.p_desc, self.p_spk, self.cs2_name, 0.0, 0.0, self.rec, False)
        n_cs, n_cs2, more = self.n_cs, self.n_cs2, self.more
        for m in more:
            if m[2] is None:
                m[2] = CSStore(self.ext, self.p_desc, self.p_spk, m[0], 0.0, 0.0, self.rec, False)
        for row in self.rows(step).tolist()[:self.batch - n_cs - self.n_nan - self.n_unit - n_cs2 - sum(m[1] for m in more)]:
            for attempt in range(4):
                try:
                    it = self.stores.item((row + attempt * 7919) % N_TRAIN, rng); items.append(anchor_man(self.stores, it, self.vocabulary) if self.anchor else it); break
                except Exception as exc:
                    skipped += 1; print(f'[data] step {step} rank {self.rank} row {row} attempt {attempt}: {exc!r}'[:300], flush=True)
        for _ in range(n_cs):
            for attempt in range(4):
                i = self.cs.draw(rng)
                try:
                    items.append(self.cs.item(i, rng)); break
                except Exception as exc:
                    skipped += 1; print(f'[data] step {step} rank {self.rank} cs row {i}: {exc!r}'[:300], flush=True)
        for _ in range(n_cs2):
            for attempt in range(4):
                i = self.cs2.draw(rng)
                try:
                    items.append(self.cs2.item(i, rng)); break
                except Exception as exc:
                    skipped += 1; print(f'[data] step {step} rank {self.rank} cs2 row {i}: {exc!r}'[:300], flush=True)
        for name, n_more, store in more:
            for _ in range(n_more):
                for attempt in range(4):
                    i = store.draw(rng)
                    try:
                        items.append(store.item(i, rng)); break
                    except Exception as exc:
                        skipped += 1; print(f'[data] step {step} rank {self.rank} {name} row {i}: {exc!r}'[:300], flush=True)
        for _ in range(self.n_unit):
            for attempt in range(4):
                i = self.unit.draw(rng)
                try:
                    items.append(self.unit.item(i, rng)); break
                except Exception as exc:
                    skipped += 1; print(f'[data] step {step} rank {self.rank} unit row {i}: {exc!r}'[:300], flush=True)
        for _ in range(self.n_nan):
            for attempt in range(4):
                i = self.nan.draw(rng)
                try:
                    items.append(self.nan.item(i, rng)); break
                except Exception as exc:
                    skipped += 1; print(f'[data] step {step} rank {self.rank} nan row {i}: {exc!r}'[:300], flush=True)
        out = collate(items); out['skipped'] = skipped; out['step'] = step
        return out
