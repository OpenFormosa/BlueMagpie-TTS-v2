#!/usr/bin/env python3
"""Mandarin + English (code-switch) text front end.  Runs in the MFA environment like renderer-v5/frontend.py, which it extends:
Latin-letter words are read by english.Lexicon (CMUdict + rules) into 'en_<ARPAbet>' phones; everything else goes through the
Mandarin front end unchanged.  One word per Latin token, bound to the Barbet token of its last character (the training rule).

  frontend_cs.py --serve           JSON lines {"text": ..., "overrides": [...]} -> {"words": [...], "prefix_token", "n_tokens", "lm_text"}
  CSFrontend()(text, align=True)   also returns, per word, the pronunciation candidates the aligner may choose from
                                   (Mandarin: dictionary variants; English: the Mandarin proxy phones in two tone patterns)
  CSFrontend()(text, heard={(a, b): phones})   training labels: the Mandarin word text[a:b] has the candidate that the aligner took, with
                                   the tones that inference would write (Frontend.spoken_tones)"""
import json, os, re, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / 'renderer-v5'))
from english import PROXY, VOWELS, Lexicon  # noqa: E402
from frontend import Frontend  # noqa: E402

LATIN = re.compile(r"[A-Za-z][A-Za-z']*")


class CSFrontend(Frontend):
    def __init__(self, use_stats=True, spell_unknown=False):
        super().__init__(use_stats); self.lex = Lexicon(); self.spell_unknown = spell_unknown
        ok = self.f.allowed_phones; self.proxy = []
        for tone in ('˥', '˥˩'):                               # the acoustic model only has toned vowels: two patterns, the aligner picks
            self.proxy.append({p: (next(c for c in (PROXY[p] + tone, PROXY[p] + '˥', PROXY[p] + '˥˩') if c in ok) if p in VOWELS else PROXY[p]) for p in PROXY})
        assert all(v in ok for m in self.proxy for v in m.values())

    def english(self, word, span):
        ph, how = self.lex.phones(word)
        if ph is None:
            if not self.spell_unknown:
                raise ValueError('unknown_english_word: ' + word)
            ph, how = self.lex.spell(word), 'spelled'
        if not ph:
            raise ValueError('unreadable_latin_token: ' + word)
        return dict(span=span, phones=['en_' + p for p in ph], n_candidates=1, word=word, lang='en', how=how,
                    candidates=[[m[p] for p in ph] for m in self.proxy])

    def __call__(self, text, overrides=(), align=False, heard=None):
        f = self.f; self.keep_candidates = align; out = []; cursor = 0; lm = list(text)
        pieces = sorted([(a, b, 'o', s) for a, b, s in overrides] + [(m.start(), m.end(), 'e', None) for m in LATIN.finditer(text)
                                                                       if not any(a < m.end() and m.start() < b for a, b, _ in overrides)])
        for a, b, kind, syl in pieces:
            out += self.words(text[cursor:a], cursor, heard); cursor = b
            if kind == 'e':
                out.append(self.english(text[a:b], [a, b]))
            else:
                out.append(dict(span=[a, b], phones=self.pinyin_phones(syl), n_candidates=1, word=text[a:b], candidates=None, forced=True))
                if b - a == len(syl) and not os.environ.get('NO_LM_SUBST'):
                    for k, s in enumerate(syl):
                        h = self.homophone(self.pinyin_phones([s]))
                        if h:
                            lm[a + k] = h
        out += self.words(text[cursor:], cursor, heard)
        if not out:
            raise ValueError('no_spoken_word_units')
        lm_text = ''.join(lm)
        prompt = f.template.render(messages=[{'role': 'user', 'content': lm_text}], add_generation_prompt=True, bos_token='<s>', eos_token='</s>')
        assert prompt.count(lm_text) == 1
        off = prompt.index(lm_text); enc = f.native_tokenizer.encode(prompt, add_special_tokens=False)
        def token_at(pos):
            return [i for i, (a, b) in enumerate(enc.offsets) if a <= off + pos < b][-1]
        prefix = [i for i, (a, b) in enumerate(enc.offsets) if a < b <= off][-1]
        for w in out:
            w['token'] = token_at(w['span'][1] - 1)
            if not align:
                w.pop('candidates', None)
        return dict(words=out, prefix_token=prefix, n_tokens=len(enc.ids), lm_text=lm_text)


def serve():
    fe = CSFrontend(spell_unknown=True); print('READY', flush=True)
    for line in sys.stdin:
        try:
            r = json.loads(line); o = fe(r['text'], r.get('overrides') or ())
        except Exception as exc:
            o = dict(error=repr(exc)[:300])
        print(json.dumps(o, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    if sys.argv[1:2] == ['--serve']:
        serve()
    else:
        fe = CSFrontend()
        for t in sys.argv[1:]:
            try:
                o = fe(t, align=True); print(t); print('  ', ' | '.join(f"{w['word']}={' '.join(w['phones'])}" + (f" ~ {' '.join(w['candidates'][0])}" if w.get('lang') == 'en' else '') for w in o['words']))
            except Exception as exc:
                print(t, 'ERROR', repr(exc)[:200])
