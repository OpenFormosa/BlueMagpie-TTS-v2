"""BlueMagpie-TTS V2: the speech engine plus the Taiwanese tone-group front end (sandhi marks, one Tâi-lô span per clause).
    from bluemagpie import BlueMagpieTTS
    tts = BlueMagpieTTS(device="cpu")
    y, info = tts.synth("[台語]阮阿母逐日去菜市仔買雞肉。")
Everything that is not plain written Taiwanese (Mandarin, English, markup, voices) goes to engine.Engine unchanged.
A place in the description ('臺北腔') picks that place's readings (nan/accent_region.py), as in engine.Engine."""
import re, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
for p in (HERE, HERE.parent / 'nan'):
    sys.path.insert(0, str(p))
TAG = '[台語]'; PUNCT = re.compile(r'[，、；：,;:！？!?。.…]+')


class BlueMagpieTTS:
    def __init__(self, **kw):
        import engine as E
        self.eng = E.Engine(**kw); self._tg = None; self._front = None

    def __getattr__(self, k):
        return getattr(self.eng, k)

    def taigi_markup(self, body, place=None):
        """written Taiwanese (Han) -> '[台語]' + one '[clause]{台: syllables with sandhi hyphens}' per clause; place: that place's readings"""
        from tg_pred import TGPred, hyphenate
        if self._tg is None:
            from tl_front import TLFront
            self._tg = TGPred(); self._front = TLFront()
        groups, _ = self._front(body); clauses = []; seps = []; cur = dict(ch='', syl=[], ok=True); pos = 0

        def close(sep):
            nonlocal cur
            if cur['syl']:
                clauses.append(cur); seps.append(sep)
            cur = dict(ch='', syl=[], ok=True)
        for a, b, syl in groups:
            m = PUNCT.search(body[pos:a])
            if m:
                close(m.group(0)[0])
            ch = body[a:b]; pos = b
            if place and len(syl) == len(ch):
                import accent_region as AR
                syl = [AR.reading(c, s, place) for c, s in zip(ch, syl)]
            cur['ch'] += ch; cur['syl'] += list(syl); cur['ok'] &= len(syl) == len(ch)
        m = PUNCT.search(body[pos:]); close(m.group(0)[0] if m else '')
        chars = [c for cl in clauses for c in cl['ch']]; syls = [s for cl in clauses for s in cl['syl']]
        if all(cl['ok'] for cl in clauses) and syls:
            end = []
            for cl in clauses:
                end += [0] * (len(cl['syl']) - 1) + [1]
            marks = self._tg(chars, syls, end)
        else:
            marks = [False] * len(syls)
        out, k = [TAG], 0
        for cl, sep in zip(clauses, seps):
            n = len(cl['syl']); out.append(f"[{cl['ch']}]{{台:{hyphenate(cl['syl'], marks[k:k + n])}}}{sep}"); k += n
        return ''.join(out)

    def synth(self, text, description=None, **kw):
        t = text.lstrip()
        if t.startswith(TAG) and '{' not in t:
            import accent_region as AR
            body = self.eng.tw_text(t[len(TAG):]); marked = self.taigi_markup(body, AR.place_of(description)[0])      # the engine puts the accent words in the description
            zh2tw, self.eng.zh2tw = self.eng.zh2tw, False
            try:
                y, info = self.eng.synth(marked, description=description, **kw)
            finally:
                self.eng.zh2tw = zh2tw
            return y, dict(info, tw_text=body, markup=marked)
        return self.eng.synth(text, description=description, **kw)
