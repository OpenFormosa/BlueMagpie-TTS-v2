"""Word / character anchors instead of phone-level alignment (STATUS 2026-11-17, item 3).

The renderer is told, for every 10 ms cell, which phone is spoken there (data_v2.controls / gen_v5.controls).  With a forced alignment the
model can only copy the aligner's phone boundaries, wrong ones included (English words aligned through Mandarin proxy phones).  Here only
the edges of a GROUP are kept: a Mandarin syllable (= a character), an English word, a silence.  Inside a group every phone gets the same
share of the time, so the input says "these phones, in this order, between these two instants" and the model places them itself.  Training
and inference use the same function on the same kind of sequence (phones with their silences and the Barbet token of each phone).
What is kept: the start and end of every character and English word, all pauses -> duration, pause and emphasis control per character."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'renderer-v5'))
from prosody import SIL, syllabify  # noqa: E402


def groups(phones, tokens, vowels, english=True):
    """group number per phone, -1 for <silence>.  English: the phones of one word (consecutive `en_` phones with the same Barbet token);
    a Taiwanese sound unit (`nan_`): alone; anything else: a syllable of prosody.syllabify over the whole sequence; a change of language
    always starts a new group.  english=False: every English phone alone (its aligned boundaries are kept; ab12: anchored English words
    were heard as worse, 2 better / 2 same / 5 worse)."""
    syl = syllabify(list(phones), vowels); out = np.full(len(phones), -1, np.int64); cur, prev = -1, None
    for k, p in enumerate(phones):
        if p == SIL:
            prev = None; continue
        key = (('e', int(tokens[k]) if tokens is not None else 0) if english else ('e1', k)) if p.startswith('en_') else ('n', k) if p.startswith('nan_') else ('z', int(syl[k]))
        if key != prev:
            cur += 1; prev = key
        out[k] = cur
    return out


def anchor_bounds(phones, start, end, tokens, vowels, english=True):
    """start / end of every phone (any integer clock) -> the same with the phones of a group spread evenly over the group's span"""
    start, end = np.asarray(start, np.int64).copy(), np.asarray(end, np.int64).copy(); g = groups(phones, tokens, vowels, english); k = 0; n = len(phones)
    while k < n:
        j = k + 1
        if g[k] >= 0:
            while j < n and g[j] == g[k]:
                j += 1
            if j - k > 1:
                a, b = int(start[k]), int(end[j - 1]); cut = a + (np.arange(j - k + 1) * (b - a)) // (j - k)
                start[k:j], end[k:j] = cut[:-1], cut[1:]
        k = j
    return start, end


def anchor_lengths(phones, lengths, tokens, vowels, english=True):
    """the same on lengths (ticks) of consecutive units: the totals per group are unchanged"""
    d = np.asarray(lengths, np.int64); e = np.cumsum(d); s, e = anchor_bounds(phones, e - d, e, tokens, vowels, english)
    return e - s


if __name__ == '__main__':
    from english import VOWELS
    from prosody import vowel_set
    ph = ['<silence>', 'en_N', 'en_UW', 'en_Z', 'tʰ', 'a˥', 'm', 'ə˩', 'n', '<silence>', 'en_HH', 'en_AH', 'en_L', 'en_OW', 'en_K', 'en_IH', 'en_T', 'en_IY']
    tk = [0, 1, 1, 1, 2, 2, 3, 3, 3, 3, 5, 5, 5, 5, 7, 7, 7, 7]; d = [10, 3, 12, 9, 5, 9, 4, 6, 3, 20, 4, 4, 5, 11, 6, 3, 3, 12]
    v = {'a˥', 'ə˩'} | {'en_' + x for x in VOWELS}
    print(groups(ph, tk, v).tolist()); print(d); print(anchor_lengths(ph, d, tk, v).tolist())
