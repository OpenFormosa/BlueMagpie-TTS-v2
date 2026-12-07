"""English words -> ARPAbet phones without a neural G2P model (pure python, no dependencies).

  Lexicon(...).phones('YouTuber') -> (['Y', 'UW', 'T', 'Y', 'UW', 'B', 'ER'], 'suffix')   or (None, 'unknown')
Cascade: short all-capital tokens are spelled letter by letter; CMUdict (models/cmudict.dict, first pronunciation, stress
digits removed); regular suffixes on a known stem; CamelCase parts; segmentation of the word into known words (coinbase =
coin + base).  A word that none of these reads is `unknown`: training skips the record, inference spells it out.

Renderer symbols are 'en_' + ARPAbet.  PROXY maps every English phone to the closest phone of the Mandarin MFA inventory:
the existing Mandarin acoustic model aligns the proxy sequence and the English phones take over the intervals one to one."""
import re
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
LETTERS = dict(A='EY', B='B IY', C='S IY', D='D IY', E='IY', F='EH F', G='JH IY', H='EY CH', I='AY', J='JH EY', K='K EY', L='EH L', M='EH M', N='EH N', O='OW',
               P='P IY', Q='K Y UW', R='AA R', S='EH S', T='T IY', U='Y UW', V='V IY', W='D AH B AH L Y UW', X='EH K S', Y='W AY', Z='Z IY')
VOWELS = {'AA', 'AE', 'AH', 'AO', 'AW', 'AY', 'EH', 'ER', 'EY', 'IH', 'IY', 'OW', 'OY', 'UH', 'UW'}
VOICELESS = {'P', 'T', 'K', 'F', 'TH', 'S', 'SH', 'CH'}
PROXY = dict(P='pʰ', B='p', T='tʰ', D='t', K='kʰ', G='k', CH='tɕʰ', JH='tɕ', F='f', V='f', TH='s', DH='t', S='s', Z='ts', SH='ʂ', ZH='ʐ', HH='x', M='m', N='n', NG='ŋ',
             L='l', R='ɻ', W='w', Y='j', AA='a', AE='a', AH='ə', AO='o', AW='aw', AY='aj', EH='e', ER='ə', EY='ej', IH='i', IY='i', OW='ow', OY='o', UH='u', UW='u')
SYMBOLS = ['en_' + p for p in sorted(PROXY)]


class Lexicon:
    def __init__(self, path=HERE / 'models/cmudict.dict'):
        self.d = {}
        for line in open(path, encoding='utf-8'):
            p = line.split('#')[0].split()
            if len(p) > 1 and '(' not in p[0]:
                self.d[p[0]] = [re.sub(r'\d', '', x) for x in p[1:]]

    def spell(self, word):
        return [p for c in word.upper() if c in LETTERS for p in LETTERS[c].split()]

    def _suffix(self, w):
        for suf in ("'s", 'ers', 'es', 's', 'ing', 'ed', 'er', 'ly'):
            stem = w[:-len(suf)]
            for s in ([stem, stem + 'e'] if suf in ('ing', 'ed', 'er', 'ers') else [stem]):
                if len(s) >= 3 and w.endswith(suf) and s in self.d:
                    b = self.d[s]; last = b[-1]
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

    @lru_cache(maxsize=200000)
    def _segment(self, w):
        """fewest known words (each >= 3 letters, or a known 2-letter word at the end) that spell w"""
        best = None
        for k in range(len(w) - 2, 2, -1):
            if w[:k] in self.d:
                rest = self.d[w[k:]] if w[k:] in self.d and len(w[k:]) >= 2 else None
                tail = [rest] if rest else (self._segment(w[k:]) if len(w) - k >= 6 else None)
                if tail and (best is None or 1 + len(tail) < len(best)):
                    best = [self.d[w[:k]]] + tail
        return best

    def phones(self, word):
        w = word.lower().strip("'")
        if not w:
            return None, 'unknown'
        if word.isupper() and (len(w) <= 3 or w not in self.d):
            return self.spell(w), 'letters'
        if w in self.d:
            return self.d[w], 'dict'
        s = self._suffix(w)
        if s:
            return s, 'suffix'
        parts = re.findall(r'[A-Z]+(?![a-z])|[A-Z]?[a-z]+', word)
        if len(parts) > 1:
            out = [self.phones(p) for p in parts]
            if all(o[0] for o in out):
                return [x for o in out for x in o[0]], 'camel'
        seg = self._segment(w) if len(w) >= 6 else None
        if seg:
            return [x for part in seg for x in part], 'compound'
        return None, 'unknown'
