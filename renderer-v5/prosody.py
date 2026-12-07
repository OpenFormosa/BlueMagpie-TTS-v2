"""Shared prosody helpers (pure numpy): syllables of an MFA Mandarin phone sequence, per-phone duration statistics, and the
elastic duration fit used for exact timing control.  Used by the training labels (prominence) and by inference (control.py)."""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TONE = '˥˦˧˨˩'
SIL = '<silence>'
CODA = {'n', 'ŋ', 'ɻ'}
strip = lambda s: ''.join(c for c in s if c not in TONE)


def vowel_set(vocab):
    """symbols that can be a syllable nucleus: everything whose toneless form also occurs with a tone mark"""
    bases = {strip(s) for s in vocab if any(c in TONE for c in s)}
    return {s for s in vocab if strip(s) in bases}


def syllabify(phones, vowels):
    """syllable index per phone (-1 for <silence>).  Onset-maximal: consonants before a nucleus belong to it, except a coda
    n / ŋ / ɻ right after the previous nucleus when another consonant follows (ŋ is always a coda)."""
    out = np.full(len(phones), -1, np.int64); syl = -1; i = 0; n = len(phones)
    while i < n:
        if phones[i] == SIL:
            i += 1; continue
        j = i
        while j < n and phones[j] != SIL:
            j += 1                                           # run [i, j) between silences
        nuc = [k for k in range(i, j) if phones[k] in vowels]
        if not nuc:
            syl += 1; out[i:j] = syl
        else:
            start = i
            for a, k in enumerate(nuc):
                syl += 1
                end = j
                if a + 1 < len(nuc):
                    cons = list(range(k + 1, nuc[a + 1]))    # consonants between this nucleus and the next
                    take = 1 if cons and phones[cons[0]] in CODA and (len(cons) >= 2 or phones[cons[0]] == 'ŋ') else 0
                    end = k + 1 + take
                out[start:end] = syl; start = end
        i = j
    return out


def phone_stats():
    """{symbol: (mean log ticks, std, elasticity)} from phone_stats.py"""
    return {k: tuple(v) for k, v in json.loads((HERE / 'data/phone_stats.json').read_text())['phones'].items()}


def elastic_fit(natural, elasticity, lo, hi, total):
    """Integer durations d (sum == total when feasible) with d_i = natural_i * exp(lambda * elasticity_i) clipped to [lo_i, hi_i].
    Units with a larger elasticity absorb more of the stretch or compression (pauses > vowels > consonants).
    -> (durations int array, feasible)"""
    natural = np.maximum(np.asarray(natural, np.float64), 1e-3); e = np.asarray(elasticity, np.float64)
    lo = np.asarray(lo, np.float64); hi = np.asarray(hi, np.float64)
    f = lambda lam: np.clip(natural * np.exp(lam * e), lo, hi)
    feasible = lo.sum() <= total <= hi.sum()
    if not feasible:
        d = lo.copy() if total < lo.sum() else hi.copy()
    else:
        a, b = -20.0, 20.0
        for _ in range(80):
            m = (a + b) / 2
            a, b = (m, b) if f(m).sum() < total else (a, m)
        d = f((a + b) / 2)
    r = np.floor(d).astype(np.int64); r = np.clip(r, np.ceil(lo).astype(np.int64), np.floor(hi).astype(np.int64))
    if feasible:                                              # largest remainder, inside the bounds
        need = int(total - r.sum()); frac = d - np.floor(d)
        order = np.argsort(-frac) if need > 0 else np.argsort(frac)
        k = 0
        while need != 0 and k < 10 * len(r):
            i = order[k % len(r)]; step = 1 if need > 0 else -1
            if lo[i] <= r[i] + step <= hi[i]:
                r[i] += step; need -= step
            k += 1
        feasible = need == 0
    return r, feasible
