#!/usr/bin/env python3
"""frontend_cs.CSFrontend with english_g2p.Reader: an English word may have several candidate pronunciations (hand lexicon,
n-best of the letter-to-phone model, letter names) and its phones carry the primary stress ('en_AH1').  Used by align_cs2.py;
a word dict has, besides the fields of frontend_cs: alts (every pronunciation as renderer symbols), owner (candidates[i] is the
proxy sequence of alts[owner[i]]) and how ('dict', 'suffix', ..., 'extra', 'g2p')."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / 'renderer-v5'))
from english_g2p import Reader, unstress  # noqa: E402
from frontend_cs import CSFrontend  # noqa: E402


class CSFrontend2(CSFrontend):
    def __init__(self, use_stats=True, voted=False):
        super().__init__(use_stats); self.reader = Reader(voted=voted)

    def english(self, word, span):
        alts, how = self.reader.alts(word)
        if not alts:
            raise ValueError('unknown_english_word: ' + word)
        cands, owner = [], []
        for i, a in enumerate(alts):
            for m in self.proxy:
                c = [m[unstress(p)] for p in a]
                if c not in cands:
                    cands.append(c); owner.append(i)
        return dict(span=span, phones=['en_' + p for p in alts[0]], alts=[['en_' + p for p in a] for a in alts], owner=owner, n_candidates=len(alts),
                    word=word, lang='en', how=how, candidates=cands)


if __name__ == '__main__':
    fe = CSFrontend2()
    for t in sys.argv[1:]:
        try:
            o = fe(t, align=True)
            print(t); print('  ', ' | '.join(f"{w['word']}[{w.get('how', '')}]={' / '.join(' '.join(a) for a in w['alts'])}" if w.get('lang') == 'en' else w['word'] or '' for w in o['words']))
        except Exception as exc:
            print(t, 'ERROR', repr(exc)[:200])
