#!/usr/bin/env python3
"""Text front end of real inference (no audio): transcript -> phone units + the Barbet token each unit is bound to.

Runs in the MFA environment (no torch):  $PY_MFA frontend.py <in.jsonl> <out.jsonl>     rows: {id, text, [phones]}
                                         $PY_MFA frontend.py --serve                    (persistent; see serve())
It is the training front end (barbet_speech.training.mfa_frontend.MandarinFrontend, pinned dictionary + G2P + memo) without
the aligner: where MFA picked one of several pronunciations by listening, inference takes the one MFA chose most often for
that word in the training corpus (data/pron_stats.json, pron_stats.py), else the dictionary's most probable one. For some
words that choice has another tone than the usual reading in Taiwan; word_tones.tsv gives the tones of those words. Integers are
read as cardinals unless they start with 0 (digit sequence).
Output per row: words = [{span, phones, token, n_candidates}], token = index (in the transcript-only prompt) of the token
holding the word's last character -- the binding rule of training; prefix_token = the token leading silence is bound to.
With `phones` in the input (MFA's choice, <silence> included) the row also gets `match` (same spoken phones)."""
import json, os, sys
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'src'))
BUNDLE = Path(os.environ.get('AF_BUNDLE', REPO / 'assets/BlueMagpie-TTS-v2'))
TEXT_LM = os.environ.get('AF_TEXT_LM', str(BUNDLE / 'text_encoder' if (BUNDLE / 'small.json').exists() else REPO / 'assets/barbet-1b-structured-sft'))      # as renderer-v2/common.py
SNAPSHOT = Path(__file__).resolve().parent / 'mfa_frontend.py'      # the Mandarin front end of training (pinned dictionary + G2P + pronunciation memo)
MFA_ROOT = BUNDLE / 'third_party/mfa_mandarin'; PINS = BUNDLE / 'tables/mfa_asset_pins.json'; MEMO = BUNDLE / 'tables/pronunciation_memo.json'
STATS = BUNDLE / 'tables/pron_stats.json'      # merge of the pron_stats.py outputs (merge_stats.py)
WORD_TONES = Path(__file__).resolve().parent / 'word_tones.tsv'      # word <tab> its tones in Taiwan, one digit per syllable (5 = neutral, a third tone before another one may be 2)
TONE_MARKS = {'˥': '1', '˧˥': '2', '˨˩˦': '3', '˥˩': '4', '˩': '5', '˧': '5', '˨': '5'}


def tones(phones):
    """['pʰ', 'i˧˥', 'f', 'u˥'] -> '21'"""
    marks = (''.join(c for c in p if c in '˥˦˧˨˩') for p in phones)
    return ''.join(TONE_MARKS.get(m, '?') for m in marks if m)


class Frontend:
    def __init__(self, use_stats=True):
        import importlib.util
        spec = importlib.util.spec_from_file_location('_mfa_frontend_v4', SNAPSHOT)      # the punctuation-repair front end of the rebuild
        module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
        pins = json.loads(PINS.read_text())
        self.f = module.MandarinFrontend(MFA_ROOT, TEXT_LM, pins['assets'], dict(path=str(MEMO), sha256=pins['memo_sha256']))
        self.keep_candidates = False
        self.stats = json.loads(STATS.read_text())['words'] if use_stats and STATS.exists() else {}
        self.word_tones = dict(line.split('\t') for line in WORD_TONES.read_text(encoding='utf-8').splitlines())
        self.prob = defaultdict(dict)
        for line in (MFA_ROOT / 'dictionary/mandarin_taiwan_mfa.dict').read_text().splitlines():
            p = line.split('\t'); self.prob[p[0]][p[-1]] = float(p[1])

    def best(self, entry):
        c = entry['candidates']
        if entry['kind'] == 'integer_reading_lattice':
            kinds = [x['kind'] for x in c]
            k = kinds.index('integer_cardinal') if 'integer_cardinal' in kinds else 0
            return c[k]['phones']
        w = entry['normalized_word']
        c = [x for x in c if tones(x['phones']) == self.word_tones.get(w)] or c
        seen = self.stats.get(w)
        if seen:                                                    # what MFA chose most often for this word in the training corpus
            known = [x for x in c if ' '.join(x['phones']) in seen]
            if known:
                return max(known, key=lambda x: seen[' '.join(x['phones'])])['phones']
        pr = self.prob.get(self.f.hanzi.toSimplified(w), {})
        return max(c, key=lambda x: pr.get(' '.join(x['phones']), 0.0))['phones']       # max keeps the first of equals

    def syllable_table(self):
        """toneless pinyin syllable -> toneless MFA phones by a vote over characters with that reading (a vote, because polyphonic
        characters carry other readings and frequent function words would dominate a frequency-weighted count)."""
        if getattr(self, '_table', None) is None:
            from collections import Counter
            from dragonmapper import transcriptions as T
            import re
            votes = defaultdict(Counter); strip = lambda x: ''.join(c for c in x if c not in '˥˦˧˨˩')
            def reading(ch):
                try:
                    py = T.accented_to_numbered(self.f.to_pinyin(ch).lower())
                except Exception:
                    return None
                return py.rstrip('12345') if re.fullmatch(r'[a-zü]+[1-5]?', py) else None
            stats = json.loads(STATS.read_text())['words'] if STATS.exists() else {}
            seen = set()
            for word, prons in stats.items():                 # one vote per character: its most frequent pronunciation in the corpus
                if len(word) == 1 and sum(prons.values()) >= 5 and reading(word):
                    votes[reading(word)][tuple(strip(x) for x in max(prons, key=prons.get).split())] += 1.0; seen.add(self.f.hanzi.toSimplified(word))
            for word, prons in self.f.dictionary.items():      # characters the corpus lacks: their dictionary pronunciations share one vote
                if len(word) == 1 and word not in seen and reading(word):
                    for p in prons:
                        votes[reading(word)][tuple(strip(x) for x in p)] += 1.0 / len(prons)
            self._table = {k: list(c.most_common(1)[0][0]) for k, c in votes.items()}
        return self._table

    def pinyin_phones(self, syllables):
        """['hang2'] or ['ㄏㄤˊ'] (one entry per syllable) -> MFA phones: segments from syllable_table() (G2P model for a syllable
        the dictionary lacks), the requested tone written on the nucleus."""
        from dragonmapper import transcriptions as T
        marks = {1: '˥', 2: '˧˥', 3: '˨˩˦', 4: '˥˩'}; tones = '˥˦˧˨˩'; out = []; allowed = self.f.allowed_phones
        for syl in syllables:
            if all(c in 'ㄅㄆㄇㄈㄉㄊㄋㄌㄍㄎㄏㄐㄑㄒㄓㄔㄕㄖㄗㄘㄙㄧㄨㄩㄚㄛㄜㄝㄞㄟㄠㄡㄢㄣㄤㄥㄦˊˇˋ˙' for c in syl):
                num = T.zhuyin_to_pinyin(syl, accented=False)
            else:
                num = syl.replace('v', 'ü').replace('u:', 'ü')
            tone = int(num[-1]) if num[-1].isdigit() else 5
            tone = 5 if tone == 0 else tone
            base = num.rstrip('012345')
            phones = self.syllable_table().get(base)
            if phones is None:
                acc = T.numbered_to_accented(base.replace('ü', 'v') + '1').lower()
                try:
                    values = self.f.rewriter(acc) if all(c in self.f.g2p_meta['graphemes'] for c in acc) else None
                except Exception:
                    values = None
                if not values:
                    raise ValueError(f'cannot read the pronunciation {syl!r}')
                phones = [''.join(c for c in x if c not in tones) for x in values[0].pronunciation.split()]
            nucleus = [k for k, p in enumerate(phones) if any(p + m in allowed for m in marks.values())]
            if not nucleus:
                raise ValueError(f'no nucleus in the pronunciation of {syl!r}')
            k = nucleus[-1]; fixed = list(phones)
            if tone == 5:
                p = 'ə' if phones[k] == 'o' and base.endswith('e') else phones[k]          # the dictionary writes the neutral e as ə
                fixed[k] = next((c for c in (p, p + '˩', p + '˧') if c in allowed), phones[k] + '˥')
            else:
                fixed[k] = phones[k] + marks[tone]
            if not set(fixed) <= allowed:
                raise ValueError(f'no pronunciation for {syl!r} in the phone inventory')
            out += fixed
        return out

    def homophone(self, phones):
        """the most frequent single character of the training corpus whose usual pronunciation is exactly `phones` (None if there is none)"""
        if getattr(self, '_homo', None) is None:
            best = {}
            for word, prons in (json.loads(STATS.read_text())['words'] if STATS.exists() else {}).items():
                if len(word) == 1 and '\u4e00' <= word <= '\u9fff':
                    p = max(prons, key=prons.get); c = sum(prons.values())
                    if c > best.get(p, ('', 0))[1]:
                        best[p] = (word, c)
            self._homo = {p: w for p, (w, c) in best.items() if c >= 20}
        return self._homo.get(' '.join(phones))

    def words(self, segment, offset):
        try:
            words, aliases = self.f.prepare(segment)
        except Exception as exc:
            if getattr(exc, 'reason', '') == 'no_spoken_word_units':
                return []
            raise
        return [dict(span=[offset + w['source_span'][0], offset + w['source_span'][1]], phones=self.best(aliases[w['alias']]),
                     n_candidates=len(aliases[w['alias']]['candidates']), word=aliases[w['alias']].get('normalized_word'),
                     candidates=[x['phones'] for x in aliases[w['alias']]['candidates']] if self.keep_candidates else None) for w in words]

    def __call__(self, text, overrides=()):
        """overrides = [[a, b, [syllables]]]: the characters text[a:b] are read as given (they form one word).
        The language model would still see the original character, whose usual reading then competes with the forced phones (most
        audibly for the tone), so the prompt text `lm_text` gets a character that is normally read that way in its place."""
        f = self.f; out = []; cursor = 0; lm = list(text)
        for a, b, syllables in sorted(overrides):
            out += self.words(text[cursor:a], cursor)
            out.append(dict(span=[a, b], phones=self.pinyin_phones(syllables), n_candidates=1, word=text[a:b], candidates=None, forced=True)); cursor = b
            if b - a == len(syllables) and not os.environ.get('NO_LM_SUBST'):       # NO_LM_SUBST=1: ablation (tone_check.py)
                for k, syl in enumerate(syllables):
                    h = self.homophone(self.pinyin_phones([syl]))
                    if h:
                        lm[a + k] = h
        lm_text = ''.join(lm)
        out += self.words(text[cursor:], cursor) if overrides else self.words(text, 0)
        if not out:
            raise ValueError('no_spoken_word_units')
        prompt = f.template.render(messages=[{'role': 'user', 'content': lm_text}], add_generation_prompt=True, bos_token='<s>', eos_token='</s>')
        assert prompt.count(lm_text) == 1
        off = prompt.index(lm_text)
        enc = f.native_tokenizer.encode(prompt, add_special_tokens=False)
        def token_at(pos):
            return [i for i, (a, b) in enumerate(enc.offsets) if a <= off + pos < b][-1]
        prefix = [i for i, (a, b) in enumerate(enc.offsets) if a < b <= off][-1]
        for w in out:
            w['token'] = token_at(w['span'][1] - 1)
        return dict(words=out, prefix_token=prefix, n_tokens=len(enc.ids), lm_text=lm_text)


def serve():
    """frontend.py --serve: one JSON request {"text": ...} per stdin line -> one JSON answer per stdout line (after the line READY).
    Loading the dictionary and the G2P model takes ~20 s, so the inference engine keeps one such process alive."""
    fe = Frontend(); print('READY', flush=True)
    for line in sys.stdin:
        try:
            r = json.loads(line); o = fe(r['text'], r.get('overrides') or ())
        except Exception as exc:
            o = dict(error=repr(exc)[:300])
        print(json.dumps(o, ensure_ascii=False), flush=True)


def main():
    if sys.argv[1:2] == ['--serve']:
        return serve()
    fe = Frontend(); n = ok = multi = fail = 0
    with open(sys.argv[1]) as fi, open(sys.argv[2], 'w') as fo:
        for line in fi:
            r = json.loads(line); n += 1
            try:
                o = fe(r['text'])
            except Exception as exc:
                fail += 1; fo.write(json.dumps(dict(id=r['id'], error=repr(exc)[:300]), ensure_ascii=False) + '\n'); continue
            o['id'] = r['id']
            if r.get('phones'):
                spoken = [p for p in r['phones'] if p != '<silence>']
                o['match'] = spoken == [p for w in o['words'] for p in w['phones']]; ok += o['match']
            multi += any(w['n_candidates'] > 1 for w in o['words'])
            fo.write(json.dumps(o, ensure_ascii=False) + '\n')
    print(json.dumps(dict(rows=n, failed=fail, with_ambiguous_word=multi, same_phones_as_MFA=ok)))


if __name__ == '__main__':
    main()
