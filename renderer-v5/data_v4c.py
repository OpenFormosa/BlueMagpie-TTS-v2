"""Training data of the v4c renderer (prominence control): the v2 loader + per-tick syllable index, nucleus mask and the
syllable's duration residual.  The prominence label itself needs the audio energy and is computed on the GPU (train_v4c.py)."""
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / 'renderer-v2'))
import data_v2  # noqa: E402
from common import N_TRAIN  # noqa: E402
from prosody import SIL, phone_stats, syllabify, vowel_set  # noqa: E402


class BoundedDesc(data_v2.DescStates):
    """at most 100 description parts open per worker (3 file descriptors each)"""
    def part(self, row):
        out = super().part(row)
        while len(self.parts) > 100:
            self.parts.pop(next(iter(self.parts)))
        return out


class Stores(data_v2.Stores):
    def __init__(self, vocabulary, p_desc, p_spk):
        super().__init__(vocabulary, p_desc, p_spk)
        self.vowels, self.stats = vowel_set(vocabulary), phone_stats()
        self.desc = BoundedDesc()                              # the nodes allow 131072 open files system-wide; 48 workers with every part open come close

    def item(self, row, rng):
        out = super().item(row, rng)
        ph = self.man[row]['phones']; u = out['phone_units']
        syl = syllabify(ph, self.vowels)
        dur = np.bincount(u, minlength=len(ph)).astype(np.float64)
        st = lambda p: self.stats.get(p, (1.8, 0.5))            # a symbol too rare for phone_stats.py: average phone
        z = np.array([0.0 if p == SIL else (np.log(max(d, 1.0)) - st(p)[0]) / max(st(p)[1], 0.2) for p, d in zip(ph, dur)])
        res = np.zeros(len(ph), np.float32)
        for s in range(int(syl.max()) + 1):
            m = syl == s
            res[m] = z[m].mean()
        out.update(syl=syl[u], vowel=np.array([p in self.vowels for p in ph])[u], dres=res[u])
        return out


def collate(items):
    out = data_v2.collate(items); b, tc = out['phones'].shape
    out['syl'] = torch.full((b, tc), -1, dtype=torch.long); out['vowel'] = torch.zeros(b, tc, dtype=torch.bool); out['dres'] = torch.zeros(b, tc)
    for j, i in enumerate(items):
        n = len(i['syl'])
        out['syl'][j, :n] = torch.from_numpy(i['syl']); out['vowel'][j, :n] = torch.from_numpy(i['vowel']); out['dres'][j, :n] = torch.from_numpy(i['dres'])
    return out


class StepBatches(data_v2.StepBatches):
    def __getitem__(self, s):
        step = self.first + s
        if self.stores is None:
            torch.set_num_threads(1)
            self.stores = Stores(self.vocabulary, self.p_desc, self.p_spk)
        rng = np.random.default_rng([self.seed, step, self.rank]); items, skipped = [], 0
        for row in self.rows(step).tolist():
            for attempt in range(4):
                try:
                    items.append(self.stores.item((row + attempt * 7919) % N_TRAIN, rng)); break
                except Exception as exc:
                    skipped += 1
                    print(f'[data] step {step} rank {self.rank} row {row} attempt {attempt}: {exc!r}'[:300], flush=True)
            else:
                raise RuntimeError('four consecutive unreadable records')
        out = collate(items); out['skipped'] = skipped; out['step'] = step
        return out
