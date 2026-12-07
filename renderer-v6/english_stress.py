"""Lexical stress of English words for the v6c renderer and the v7 timing model.

english.Lexicon drops the stress digits of CMUdict, so the models had to guess the stressed syllable from the word itself: fine
for frequent words, not for rare ones (analysis-weak, STATUS 2026-11-15).  StressLexicon keeps them:
  StressLexicon().stressed('YouTuber') -> (['Y', 'UW1', 'T', 'Y', 'UW1', 'B', 'ER'], 'suffix')
the same cascade and the same phones as Lexicon.phones (asserted by `english_stress.py --check`), a vowel with primary stress
carries the digit 1; secondary stress and no stress are not distinguished.  Renderer symbols: 'en_' + phone, the 15 new ones
(STRESS_SYMBOLS, 'en_AA1' ...) are appended after english.SYMBOLS so the ids of every older symbol stay what they were.
restress(row, lex): the phones of a training record (aligned without stress) with the stressed symbols put in, from its text."""
import json, re, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from english import LETTERS, VOICELESS, VOWELS, Lexicon  # noqa: E402

STRESS_SYMBOLS = ['en_' + v + '1' for v in sorted(VOWELS)]
LATIN = re.compile(r"[A-Za-z][A-Za-z']*")
LETTERS1 = {}
for _c, _p in LETTERS.items():                               # a letter name is stressed on its first vowel (W: 'D AH1 B AH L Y UW')
    _out, _done = [], False
    for _x in _p.split():
        _out.append(_x + '1' if _x in VOWELS and not _done else _x); _done = _done or _x in VOWELS
    LETTERS1[_c] = _out


def base(symbol):
    """'en_AA1' -> 'en_AA' (anything else unchanged)"""
    return symbol[:-1] if symbol.startswith('en_') and symbol.endswith('1') else symbol


class StressLexicon(Lexicon):
    def __init__(self, path=HERE / 'models/cmudict.dict'):
        super().__init__(path); self.raw = {}
        for line in open(path, encoding='utf-8'):
            p = line.split('#')[0].split()
            if len(p) > 1 and '(' not in p[0]:
                self.raw[p[0]] = [x[:-1] + '1' if x.endswith('1') else re.sub(r'\d', '', x) for x in p[1:]]

    def _suffix1(self, w):
        for suf in ("'s", 'ers', 'es', 's', 'ing', 'ed', 'er', 'ly'):
            stem = w[:-len(suf)]
            for s in ([stem, stem + 'e'] if suf in ('ing', 'ed', 'er', 'ers') else [stem]):
                if len(s) >= 3 and w.endswith(suf) and s in self.d:
                    b = self.raw[s]; last = self.d[s][-1]
                    if suf in ("'s", 's', 'es'):
                        return b + (['IH', 'Z'] if last in ('S', 'Z', 'SH', 'ZH', 'CH', 'JH') else ['S'] if last in VOICELESS else ['Z'])
                    if suf == 'ers':
                        return b + ['ER', 'Z']
                    if suf == 'ing':
                        return b + ['IH', 'NG']
                    if suf == 'ed':
                        return b + (['IH', 'D'] if last in ('T', 'D') else ['T'] if last in VOICELESS else ['D'])
                    return b + (['ER'] if suf == 'er' else ['L', 'IY'])
        return None

    def _segment1(self, w):
        """the words of Lexicon._segment (same search, so the same split), as their stressed pronunciations"""
        best = None
        for k in range(len(w) - 2, 2, -1):
            if w[:k] in self.d:
                rest = [self.raw[w[k:]]] if w[k:] in self.d and len(w[k:]) >= 2 else None
                tail = rest if rest else (self._segment1(w[k:]) if len(w) - k >= 6 else None)
                if tail and (best is None or 1 + len(tail) < len(best)):
                    best = [self.raw[w[:k]]] + tail
        return best

    def stressed(self, word):
        w = word.lower().strip("'")
        if not w:
            return None, 'unknown'
        if word.isupper() and (len(w) <= 3 or w not in self.d):
            return self.spell1(w), 'letters'
        if w in self.d:
            return self.raw[w], 'dict'
        s = self._suffix1(w)
        if s:
            return s, 'suffix'
        parts = re.findall(r'[A-Z]+(?![a-z])|[A-Z]?[a-z]+', word)
        if len(parts) > 1:
            out = [self.stressed(p) for p in parts]
            if all(o[0] for o in out):
                return [x for o in out for x in o[0]], 'camel'
        seg = self._segment1(w) if len(w) >= 6 else None
        if seg:
            return [x for part in seg for x in part], 'compound'
        return None, 'unknown'

    def spell1(self, word):
        return [p for c in word.upper() if c in LETTERS1 for p in LETTERS1[c]]

    def read(self, word, spell_unknown=False):
        """stressed phones of a word the way the front end reads it (frontend_cs.CSFrontend.english) or None"""
        ph, how = self.stressed(word)
        if ph is None and spell_unknown:
            ph = self.spell1(word)
        return ph or None


def restress(row, lex, spell_unknown=False):
    """row['phones'] with the primary-stressed vowels of its English words renamed ('en_AH' -> 'en_AH1'); the record is returned
    unchanged (and False) when its English phones are not exactly what the lexicon reads from its text."""
    ph = row['phones']; idx = [k for k, p in enumerate(ph) if p.startswith('en_')]
    if not idx:
        return row, True
    if row.get('stressed'):                                  # aligned with the stressed symbols already (align_cs2.py)
        return row, True
    new = []
    for w in LATIN.findall(row['text']):
        r = lex.read(w, spell_unknown)
        if r is None:
            return row, False
        new += ['en_' + x for x in r]
    if len(new) != len(idx) or any(base(n) != ph[k] for n, k in zip(new, idx)):
        return row, False
    ph = list(ph)
    for n, k in zip(new, idx):
        ph[k] = n
    return dict(row, phones=ph), True


if __name__ == '__main__':
    lex = StressLexicon()
    if sys.argv[1:2] == ['--check']:                         # same phones as english.Lexicon for every Latin word type of the corpus index
        words = json.loads((HERE / 'data/en_words.json').read_text()); bad = n1 = 0
        for w in words:
            a, how = lex.phones(w); b, how1 = lex.stressed(w)
            if a is None or b is None:
                bad += (a is None) != (b is None); continue
            bad += [re.sub(r'\d', '', x) for x in b] != a or how != how1; n1 += any(x.endswith('1') for x in b)
        print(f'{len(words)} word types: {bad} disagree with english.Lexicon; {n1} read with a primary stress')
        sp = [w for w in ('W', 'ETF', 'AI') if lex.spell1(w) and [re.sub(r'\d', '', x) for x in lex.spell1(w)] != lex.spell(w)]
        print('letter names differ:', sp)
    else:
        for w in sys.argv[1:]:
            print(w, lex.stressed(w))
