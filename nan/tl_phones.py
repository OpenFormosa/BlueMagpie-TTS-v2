"""Taiwanese as PHONES (the phone path, 2026-11-17: the unit path loses the syllables — real units through the renderer are heard with 82 %
syllable errors).  A Tâi-lô syllable with its tone digit becomes
    initial            tl_p tl_ph tl_b tl_m tl_t tl_th tl_n tl_l tl_k tl_kh tl_g tl_ng tl_h tl_ts tl_tsh tl_s tl_j
    vowels, in order   tl_<a|e|i|o|u|oo>[~]<tone>      '~' = nasal (-nn); the tone sits on every vowel, as in the Mandarin phones
    syllabic nasal     tl_m<tone>, tl_ng<tone>          (m7, hng5)
    coda               tl_mc tl_nc tl_ngc tl_pc tl_tc tl_kc tl_hc
Tones 1 2 3 4 5 7 8 (6 -> 2, 9 -> 5, none -> 1 / 4): the tone as WRITTEN (citation tone); the sandhi is left to the model, as the Mandarin
third tone is.  122 symbols; in the renderer they are the unit rows after the 200 of the unit path: ROW['tl_a1'] = 'nan_u2xx'.
  phones_of(syl)  -> the aligner's phones (no tones; codas m / n / ng share the initials' models): same length as symbols_of(syl)
  symbols_of(syl) -> the renderer's symbols
Both return None for a syllable that is not Tâi-lô (pinyin, a recogniser's fragment).
SANDHI (2026-11-18): the tone-carrying symbols once more with an 's' (tl_a1s ...: 98 symbols, rows ROW_S after the 122): a syllable INSIDE a
word that is not its last one (joined to the next by a hyphen: tsi̍t-khùn-á -> tsit8* khun3* a2) — there the sandhi tone is certain, and
the renderer could only guess the word from the Han text (v8a 45,000: tone errors 13.8 % on these syllables, 4.6 % on word-final ones,
nan/err_types.py).  symbols_of(syl, link=True) writes them; BASE_OF maps a sandhi row back to its plain row (timing model, old renderers)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from tailo_text import split as _split  # noqa: E402
INITIALS = ['p', 'ph', 'b', 'm', 't', 'th', 'n', 'l', 'k', 'kh', 'g', 'ng', 'h', 'ts', 'tsh', 's', 'j']; VOWELS = ['a', 'e', 'i', 'o', 'u', 'oo']; TONES = '1234578'; CODAS = ['m', 'n', 'ng', 'p', 't', 'k', 'h']
SYMBOLS = ['tl_' + i for i in INITIALS] + [f'tl_{v}{n}{t}' for v in VOWELS for n in ('', '~') for t in TONES] + [f'tl_{s}{t}' for s in ('m', 'ng') for t in TONES] + ['tl_' + c + 'c' for c in CODAS]
BASE = 200; ROW = {s: f'nan_u{BASE + k:03d}' for k, s in enumerate(SYMBOLS)}; SYM = {v: k for k, v in ROW.items()}
SANDHI = [s + 's' for s in SYMBOLS if s[-1] in TONES]; ROW_S = {s: f'nan_u{BASE + len(SYMBOLS) + k:03d}' for k, s in enumerate(SANDHI)}; SYM.update({v: k for k, v in ROW_S.items()}); BASE_OF = {ROW_S[s]: ROW[s[:-1]] for s in SANDHI}


def split(syl):
    """tailo_text.split, with the syllabic nasal alone ('ng5', 'm7': no initial)"""
    base = syl.rstrip('0123456789')
    return ('', base, syl[len(base):]) if base in ('ng', 'm') else _split(syl)


def _parts(syl):
    ini, fin, tone = split(syl); nas = 'nn' in fin; fin = fin.replace('nn', ''); out = []; i = 0; vowel = False
    if fin in ('m', 'ng'):                                    # syllabic nasal
        return ini, [('syl', fin)], tone
    while i < len(fin):
        for t in ('oo', 'ng', 'a', 'e', 'i', 'o', 'u', 'm', 'n', 'p', 't', 'k', 'h'):
            if fin.startswith(t, i):
                if t in VOWELS:
                    if out and out[-1][0] == 'coda':
                        return None                           # a vowel after a coda
                    out.append(('vowel', t + ('~' if nas else ''))); vowel = True
                else:
                    if not vowel:
                        return None
                    out.append(('coda', t))
                i += len(t); break
        else:
            return None
    if not vowel or sum(k == 'vowel' for k, _ in out) > 3 or sum(k == 'coda' for k, _ in out) > 2:
        return None
    return ini, out, tone


def tone_of(tone, checked):
    t = {'6': '2', '9': '5'}.get(tone, tone)
    return t if t in TONES else ('4' if checked else '1')


def phones_of(syl):
    p = _parts(syl)
    if p is None:
        return None
    ini, seg, _ = p
    return ([ini] if ini else []) + [x if k != 'coda' or x in ('m', 'n', 'ng') else x + 'c' for k, x in seg]


def symbols_of(syl, link=False):
    p = _parts(syl)
    if p is None:
        return None
    ini, seg, tone = p; t = tone_of(tone, any(k == 'coda' and x in 'ptkh' for k, x in seg)) + ('s' if link else '')
    return (['tl_' + ini] if ini else []) + [f'tl_{x}{t}' if k != 'coda' else f'tl_{x}c' for k, x in seg]
