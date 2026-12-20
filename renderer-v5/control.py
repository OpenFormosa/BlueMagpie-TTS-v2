"""Inline control markup and exact timing for dubbing (pure python / numpy; used by engine.py).

Markup (may be nested one inside another):
    [文字]{1.5s}          the bracketed text takes exactly 1.5 s
    [文字]{x1.3}          the bracketed text is 1.3 times as long as it would be (x0.8 = shorter / faster)
    [字]{重}  [字]{重重}   emphasis, two strengths (also ! and !!)
    [多謝]{台:to-siā}     the bracketed text is said in TAIWANESE with this Tâi-lô reading (tone marks or digits: to1-sia7); works inside a
                         Mandarin sentence and inside a `[台語]` one (engine: Tâi-lô -> units model, nan/tl2u.py); also {tl:...}
    [行]{hang2}           pronunciation in pinyin with tone digit (5 or 0 = neutral), one syllable per character:
    [銀行]{yin2 hang2}     ... or in zhuyin: [行]{ㄏㄤˊ}
    {0.5s}                a pause of exactly 0.5 s at this point
    {@3.2s}               the speech that follows starts 3.2 s after the beginning (dubbing cue)
    {@3.2-5.0s}           ... and has to be finished by 5.0 s (a subtitle cue)
Attributes can be combined: [行]{hang2 重}.

parse(text) -> Parsed(text, spans, pauses, anchors) with character offsets into the clean text.
plan_chunk(...) turns the timing model's natural durations into the final integer plan (emphasis, rates, pauses, exact spans, total)."""
import re
from dataclasses import dataclass, field

import numpy as np

from prosody import SIL, elastic_fit

DIGITS = '零一二三四五六七八九'
ZHUYIN = 'ㄅㄆㄇㄈㄉㄊㄋㄌㄍㄎㄏㄐㄑㄒㄓㄔㄕㄖㄗㄘㄙㄧㄨㄩㄚㄛㄜㄝㄞㄟㄠㄡㄢㄣㄤㄥㄦˊˇˋ˙'
EMPH_SCALE = {1: 1.25, 2: 1.5}                       # how much longer an emphasised syllable is
PAUSE_ELASTICITY, COMMA_PAUSE = 2.0, 12              # pauses absorb more of a stretch; pause opened at a comma when stretching a lot


class MarkupError(ValueError):
    pass


def normalise_plain(text, latin=False):
    """Spell out what the Mandarin front end cannot read by itself; refuse what it would read wrongly (same rules as before)."""
    text = re.sub(r'(\d+)\.(\d+)\s*[%％]', lambda m: '百分之' + m.group(1) + '點' + ''.join(DIGITS[int(c)] for c in m.group(2)), text)
    text = re.sub(r'(\d+)\s*[%％]', lambda m: '百分之' + m.group(1), text)
    text = re.sub(r'(\d+)\.(\d+)', lambda m: m.group(1) + '點' + ''.join(DIGITS[int(c)] for c in m.group(2)), text)
    if not latin and re.search(r'[A-Za-z]', text):
        raise MarkupError('Latin letters are not supported (the renderer was trained on Taiwan Mandarin only): ' + text[:60])
    return text.replace('\n', '。')


@dataclass
class Parsed:
    text: str = ''
    spans: list = field(default_factory=list)        # dict(a, b, dur=sec|None, rate=float|None, emph=0|1|2, pron=[syllables]|None)
    pauses: list = field(default_factory=list)       # (position, seconds)
    anchors: list = field(default_factory=list)      # (position, start seconds, end seconds or None)


def _attrs(body):
    out = dict(dur=None, rate=None, emph=0, pron=None, say=None, tl=None); pron = []; tl = None
    for tok in re.split(r'[\s,，]+', body.strip()):
        if not tok:
            continue
        m = re.match(r'(?:台羅|台|臺羅|臺|tl)[:：](.*)', tok)
        if m:                                                  # Tâi-lô reading: this token and the following ones that are not another attribute
            tl = [m.group(1)] if m.group(1) else []; continue
        if tl is not None and not re.fullmatch(r'\d+(\.\d+)?s|x\d+(\.\d+)?|重|重重|!|!!|！|！！|emph|emph2|=.+', tok):
            tl.append(tok); continue
        if tok.startswith('=') and len(tok) > 1:              # [便當]{=飯包}: Taiwanese only, the stretch is said as if the text were 飯包
            out['say'] = tok[1:]
        elif re.fullmatch(r'\d+(\.\d+)?s', tok):
            out['dur'] = float(tok[:-1])
        elif re.fullmatch(r'x\d+(\.\d+)?', tok):
            out['rate'] = float(tok[1:])
        elif tok in ('重', '!', '！', 'emph'):
            out['emph'] = 1
        elif tok in ('重重', '!!', '！！', 'emph2'):
            out['emph'] = 2
        elif re.fullmatch(r'[a-zü:]+[0-5]', tok) or all(c in ZHUYIN for c in tok):
            pron.append(tok)
        else:
            raise MarkupError(f'unknown attribute {tok!r} in {{{body}}}')
    out['pron'] = pron or None; out['tl'] = ' '.join(tl) if tl else None
    if tl is not None and not tl:
        raise MarkupError(f'no Tâi-lô after 台: in {{{body}}}')
    if out['dur'] is not None and out['dur'] <= 0 or out['rate'] is not None and not 0.3 <= out['rate'] <= 3:
        raise MarkupError(f'bad duration / rate in {{{body}}}')
    return out


def parse(raw, latin=False, rewrite=None, pre=None):
    """latin=True: English words are allowed in the text (a renderer trained on code-switch data).  rewrite: a function applied to every
    stretch of plain text after normalisation, before any offset is taken (the engine writes 'pretrain' as 'pre train' with it); pre: the same
    before normalisation (reading/num_reader.NumberReader decides how the numbers are read)."""
    p = Parsed(); parts = []; stack = []; i = 0; buf = []
    def flush():
        if buf:
            t = ''.join(buf); t = normalise_plain(pre(t) if pre else t, latin); parts.append(rewrite(t) if rewrite else t); buf.clear()
    pos = lambda: sum(len(x) for x in parts)
    while i < len(raw):
        c = raw[i]
        if c == '[':
            flush(); stack.append(pos()); i += 1
        elif c == ']':
            m = re.match(r'\]\{([^{}]*)\}', raw[i:])
            if not m or not stack:
                raise MarkupError('"]" must close a "[" and be followed by {attributes}: ' + raw[max(0, i - 10):i + 10])
            flush(); a = stack.pop(); b = pos()
            if b <= a:
                raise MarkupError('empty [] span')
            p.spans.append(dict(a=a, b=b, **_attrs(m.group(1)))); i += m.end()
        elif c == '{':
            m = re.match(r'\{(@?)(\d+(?:\.\d+)?)(?:-(\d+(?:\.\d+)?))?s\}', raw[i:])
            if not m or (m.group(3) and not m.group(1)):
                raise MarkupError('a standalone {..} must be a pause {0.5s} or a cue {@3.2s} / {@3.2-5.0s}: ' + raw[i:i + 16])
            flush()
            if m.group(1):
                p.anchors.append((pos(), float(m.group(2)), float(m.group(3)) if m.group(3) else None))
            else:
                p.pauses.append((pos(), float(m.group(2))))
            i += m.end()
        else:
            buf.append(c); i += 1
    flush()
    if stack:
        raise MarkupError('"[" without "]{..}"')
    p.text = ''.join(parts)
    times = [t for _, t, _ in p.anchors]
    if times != sorted(times) or len(set(times)) != len(times) or any(e is not None and e <= t for _, t, e in p.anchors):
        raise MarkupError('cue times {@..s} must increase')
    for s in p.spans:
        if s['pron'] and any(s2 is not s and s2['pron'] and s2['a'] < s['b'] and s['a'] < s2['b'] for s2 in p.spans):
            raise MarkupError('pronunciation spans must not overlap')
    return p


def split_spans(text, max_chars=60, hard=(), protect=()):
    """chunks (a, b) of at most max_chars characters, cut after sentence punctuation (then commas); always cut at `hard`
    positions (cues), never inside a `protect` span (exact-duration and pronunciation spans)."""
    n = len(text); ok = lambda c: not any(a < c < b for a, b in protect)
    strong = [m.end() for m in re.finditer(r'[。！？!?；;]+', text)]; weak = [m.end() for m in re.finditer(r'[，、,：:]+', text)]
    out, start = [], 0
    for end in sorted(set(h for h in hard if 0 < h < n) | {n}):
        s = start
        while end - s > max_chars:
            cand = [c for c in strong if s < c <= s + max_chars and c < end and ok(c)] or [c for c in weak if s < c <= s + max_chars and c < end and ok(c)]
            c = cand[-1] if cand else next((c for c in range(s + max_chars, end) if ok(c)), end)
            if c >= end:
                break
            out.append((s, c)); s = c
        out.append((s, end)); start = end
    return [(a, b) for a, b in out if re.search(r'[一-鿿0-9A-Za-z]', text[a:b])]


def plan_chunk(phones, char_of, natural, pause, elasticity, spans, pauses, punct_after, total=None, fit='fill', edge=3, tail=None):
    """Final integer plan of one chunk.
      phones      symbols of the spoken phones (N)                char_of   (a, b) character span each phone belongs to
      natural     the timing model's durations in ticks (N)        pause     its pauses: [lead, after phone 1, ..., after phone N]
      elasticity  per phone                                         punct_after  True where a comma-like mark follows the phone
      spans       local spans with phone index sets: dict(idx=[...], dur, rate, emph)     pauses  [(phone index or -1 for the lead, ticks)]
      total       ticks the whole chunk must take (None = natural)   fit   'fill' exact | 'max' only compress
      tail        with natural timing (total None), the least silence after the last phone in ticks, unless `pauses` sets it (engine END_PAUSE)
    -> dur (N), pause (N + 1), stress (N), report"""
    n = len(phones); d = np.asarray(natural, np.float64).copy(); p = np.asarray(pause, np.float64).copy(); stress = np.zeros(n, np.int64)
    fixed_d = np.zeros(n, bool); fixed_p = np.zeros(n + 1, bool); report = dict(natural_ticks=float(d.sum() + p.sum()), infeasible=[])
    for s in spans:                                           # emphasis and relative rate first: they change what "natural" means
        idx = np.asarray(s['idx'], np.int64)
        if s.get('emph'):
            stress[idx] = np.maximum(stress[idx], s['emph']); d[idx] *= EMPH_SCALE[s['emph']]
        if s.get('rate'):
            d[idx] *= s['rate']; inner = idx[:-1] + 1; p[inner] *= s['rate']
    for k, ticks in pauses:
        p[k + 1] = ticks; fixed_p[k + 1] = True
    # two exact-duration spans that touch in the text ([看]{0.38s}[到]{0.24s}: nothing between them, not even punctuation)
    # get no pause between them unless the markup writes one, so that they take exactly the sum of their durations.  Without
    # this the timing model's own pause at that boundary stays free and can add silence between spans meant to be contiguous.
    timed = sorted((s for s in spans if s.get('dur') and len(s['idx'])), key=lambda s: min(s['idx']))
    for s, t in zip(timed, timed[1:]):
        j = max(s['idx'])
        if s.get('b') is not None and s.get('b') == t.get('a') and min(t['idx']) == j + 1 and not fixed_p[j + 1]:
            p[j + 1] = 0; fixed_p[j + 1] = True
    if tail is not None and total is None and not fixed_p[n]:
        p[n] = max(p[n], tail)                                # room for the release of the last syllable

    def fit_units(di, pi, target, label):
        """di: phone indices, pi: pause slots that may flex -> writes d, p; returns feasibility"""
        di = [i for i in di if not fixed_d[i]]; pi = [i for i in pi if not fixed_p[i]]
        rest = target - sum(d[i] for i in range(n) if i in set(label['all_d']) and fixed_d[i]) - sum(p[i] for i in label['all_p'] if fixed_p[i])
        nat = float(sum(d[i] for i in di) + sum(p[i] for i in pi))
        if nat > 0 and rest / nat > 1.25:                      # a long stretch: open pauses at commas instead of only slowing the speech
            for i in pi:
                if p[i] == 0 and i >= 1 and punct_after[i - 1]:
                    p[i] = COMMA_PAUSE
        act = [i for i in pi if p[i] > 0]
        for _ in range(4):
            x = np.array([d[i] for i in di] + [p[i] for i in act]); e = np.array([elasticity[i] for i in di] + [PAUSE_ELASTICITY] * len(act))
            lo = np.array([max(2.0, 0.35 * d[i]) for i in di] + [0.0] * len(act)); hi = np.array([max(4.0 * d[i], d[i] + 4) for i in di] + [max(6 * p[i], 150.0) for i in act])
            r, ok = elastic_fit(x, e, lo, hi, int(round(rest)))
            tiny = [j for j, i in enumerate(act) if 0 < r[len(di) + j] < 3]
            if not tiny:
                break
            for j in tiny:                                    # a 10-20 ms pause is not a pause: close it and fit again
                p[act[j]] = 0
            act = [i for i in act if p[i] > 0]
        for j, i in enumerate(di):
            d[i] = r[j]; fixed_d[i] = True
        for i in pi:
            p[i] = 0 if i not in act else r[len(di) + act.index(i)]; fixed_p[i] = True
        return ok

    for s in sorted((s for s in spans if s.get('dur')), key=lambda s: len(s['idx'])):       # inner exact spans first
        idx = list(s['idx']); inner = [i + 1 for i in idx[:-1]]
        ok = fit_units(idx, inner, round(s['dur'] * 100), dict(all_d=idx, all_p=inner))
        if not ok:
            report['infeasible'].append(dict(kind='span', seconds=s['dur']))
    if total is not None:
        p[0] = min(p[0], edge) if not fixed_p[0] else p[0]; p[n] = min(p[n], edge) if not fixed_p[n] else p[n]
        fixed_p[0] = fixed_p[n] = True                        # lead / tail stay short so the speech fills the window
        now = float(d.sum() + p.sum())
        if fit == 'fill' or now > total:
            ok = fit_units(range(n), range(1, n), total, dict(all_d=range(n), all_p=range(n + 1)))
            if not ok:
                report['infeasible'].append(dict(kind='total', ticks=int(total)))
    d = np.maximum(np.round(d), 1).astype(np.int64); p = np.round(p).astype(np.int64)
    report['ticks'] = int(d.sum() + p.sum())
    return d, p, stress, report
