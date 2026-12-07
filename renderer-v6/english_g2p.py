"""English words that CMUdict and the rules of english.py do not read: hand lexicon, then the letter-to-phone model.

Reader().alts(word) -> ([pronunciation, ...] best first, how); a pronunciation is a list of ARPAbet phones, the vowel with primary
stress carries the digit 1 (english_stress.py).  The cascade:
  1. english_stress.StressLexicon (CMUdict, suffixes, CamelCase, upper-case letter names): one pronunciation, unchanged
  1b. a word the lexicon reads as a COMPOUND of dictionary words ('pretrain', 'Substack'): the lexicon takes the split with the longest
     first word (pret+rain, subs+tack).  Here the letter-to-phone model is the referee: among the two-word splits (also re-/un-/de-/co-
     + word): (a) both words common in the corpus (models/en_common.json, >= 20 occurrences; the nearest to the model's reading
     if several: 'pre+train', 'back+propagation', 'hip+hop') -> that split is the only reading, how = 'split' ('compound' when it is
     the lexicon's own); (b) else a split that differs from the model's reading in at most one phone, else the model's reading
     ('validator', names glued from unrelated words: kam+ala), followed by the model's other alternatives and the lexicon's reading:
     how = 'g2p' -- these are names, the aligner picks and vote_g2p.py votes as for unread words (how = 'voted').
     Needs the model or the word in the table (data/g2p_words_compound.json).
  2. models/extra.dict            hand-written frequent brand / people names                           how = 'extra'
  3. the n-best list of g2p.py    from the table data/g2p_words.json (computed once for every such word of the corpus, so the MFA
     environment needs no torch) or, with model=True, from the model itself; words of at most 5 letters also get their letter
     names as the last alternative ('tw', 'ml')                                                        how = 'g2p'
  4. models/g2p_lexicon.json      {word: pronunciation}: for a word that occurs in the training corpus, the alternative the aligner
     chose most often (vote_g2p.py); it replaces the first place of 3 at inference                     how = 'voted'
The aligner (align_cs2.py) takes every alternative as a candidate pronunciation and picks; inference uses the first."""
import json, re, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from english_stress import StressLexicon  # noqa: E402

LETTERS = "abcdefghijklmnopqrstuvwxyz'"
TABLE = HERE / 'data/g2p_words.json'; TABLE2 = HERE / 'data/g2p_words_compound.json'; VOTED = HERE / 'models/g2p_lexicon.json'; COMMON = HERE / 'models/en_common.json'; EXTRA = HERE / 'models/extra.dict'


def key(word):
    return ''.join(c for c in word.lower() if c in LETTERS)[:40]


def unstress(p):
    return p[:-1] if p.endswith('1') else p


PREFIX = {'re': ['R', 'IY'], 'un': ['AH', 'N'], 'de': ['D', 'IY'], 'co': ['K', 'OW']}     # two-letter prefixes the lexicon's split never tries


def distance(a, b):
    d = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(b) + 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (a[i - 1] != b[j - 1]))
    return d[-1]


class Reader:
    def __init__(self, table=True, voted=True, model=False, device='cpu'):
        self.lex = StressLexicon(); self.extra = {}
        for line in open(EXTRA, encoding='utf-8'):
            p = line.split('#')[0].split()
            if len(p) > 1:
                self.extra[p[0]] = [x[:-1] + '1' if x.endswith('1') else re.sub(r'\d', '', x) for x in p[1:]]
        self.table = {key(w): v for w, v in json.load(open(TABLE)).items()} if table and TABLE.exists() else {}
        if table and TABLE2.exists():
            self.table.update({key(w): v for w, v in json.load(open(TABLE2)).items() if key(w) not in self.table})
        self.voted = json.load(open(VOTED)) if voted and VOTED.exists() else {}
        self.common = json.load(open(COMMON)) if COMMON.exists() else {}
        self.g2p = None
        if model:
            from g2p import G2P
            self.g2p = G2P(device=device)

    def nbest(self, w, k=4):
        out = [list(a) for a in self.table.get(w, [])][:k]
        return out if out or self.g2p is None else [p for p, _ in self.g2p.nbest(w, k)]

    def splits(self, w):
        """every split of w into two dictionary words (the first of >= 3 letters or a prefix of PREFIX) with its stressed phones"""
        d, raw = self.lex.d, self.lex.raw
        return [(w[:k], w[k:], (raw[w[:k]] if k >= 3 else PREFIX[w[:k]]) + raw[w[k:]]) for k in range(2, len(w) - 1)
                if w[k:] in d and ((k >= 3 and w[:k] in d) or (w[:k] in PREFIX and len(w) - k >= 4))]

    def compound(self, w, ph, k=4):
        """a word read as a compound: (alternatives best first, how)"""
        if w in self.extra:
            return [self.extra[w]], 'extra'
        nb = self.nbest(w, k)
        if not nb:
            return [ph], 'compound'
        top = [unstress(p) for p in nb[0]]
        freq = lambda x: 10 ** 6 if x in PREFIX else self.common.get(x, 0) if len(x) >= 3 and [unstress(p) for p in self.lex.raw[x]] != [unstress(p) for p in self.lex.spell1(x)] else 0   # 'rna' is spelled
        both = lambda s: max(freq(s[1]), 20) if s[0] in PREFIX else min(freq(s[0]), freq(s[1]))      # a prefix + any dictionary word counts as common
        c = [(both(s) < 20, distance([unstress(p) for p in s[2]], top), -both(s), s[2]) for s in self.splits(w)]
        c = sorted(x for x in c if not x[0] or x[1] <= 1)                        # two common words first, then a split near the model's reading
        if c and not c[0][0]:
            return [c[0][3]], ('compound' if c[0][3] == ph else 'split')         # a real compound: one reading, the aligner has no say
        first = c[0][3] if c else nb[0]
        if w in self.voted:
            first = list(self.voted[w])
        out = [first] + [a for a in ([c[0][3]] if c else []) + nb + [ph] if a != first]
        seen = []; out = [a for a in out if not (a in seen or seen.append(a))]
        if ph not in out[:k + 1]:
            out = out[:k] + [ph]                                                 # the lexicon's own reading is always a candidate
        return out[:k + 1], ('voted' if w in self.voted else 'compound' if first == ph else 'g2p')

    def split_at(self, word):
        """k when the word is a real compound that this reader splits as word[:k] + word[k:] (both dictionary words of >= 3 letters) and
        the lexicon splits differently (how = 'split'); else None.  The engine then writes it as two words."""
        ph, how = self.lex.stressed(word); w = key(word)
        if how != 'compound' or w != word.lower() or w in self.extra:
            return None
        a, h = self.compound(w, ph)
        if h != 'split':
            return None
        for x, y, p in self.splits(w):
            if p == a[0] and x not in PREFIX and len(y) >= 3:
                return len(x)
        return None

    def alts(self, word, k=4):
        ph, how = self.lex.stressed(word)
        if ph is not None:
            return self.compound(key(word), ph, k) if how == 'compound' else ([ph], how)
        w = key(word)
        if w in self.extra:
            return [self.extra[w]], 'extra'
        pre = [s for s in self.splits(w) if s[0] in PREFIX] if len(w) >= 6 else []      # 'unstake': prefix + dictionary word
        if pre:
            return [pre[0][2]], 'split'
        out = self.nbest(w, k); how = 'g2p'
        if w in self.voted:
            v = list(self.voted[w]); out = [v] + [a for a in out if a != v]; how = 'voted'
        if w and len(w) <= 5:
            sp = self.lex.spell1(w)
            if sp and not any(c in 'aeiouy' for c in w) and how != 'voted':      # no vowel letter ('tw', 'ml', 'pcie'): letter names first
                out = [sp] + [x for x in out if x != sp]
            elif sp and sp not in out:
                out.append(sp)
        return (out, how) if out else (None, 'unknown')

    def read(self, word):
        """the pronunciation used at inference (stressed phones) or None"""
        a, _ = self.alts(word)
        return a[0] if a else None


if __name__ == '__main__':
    r = Reader(model='--model' in sys.argv)
    for w in sys.argv[1:]:
        if w != '--model':
            a, how = r.alts(w); print(w, how, ' | '.join(' '.join(x) for x in a or []))
