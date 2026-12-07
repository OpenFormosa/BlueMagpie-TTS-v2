#!/usr/bin/env python3
"""Two general accent rules for Taiwanese written in Han characters.  The model says the Tâi-lô it is given, so an accent is chosen
by rewriting the reading before it reaches the engine.  nan/accent_region.py uses these rules for the characters that the Ministry
of Education's place table does not list.
  zq = '漳' | '泉' | None   the e / ue class (買 賣 濟 細 底 雞 八 會 鞋 ...): 漳 says -e, 泉 says -ue
  jl = 'j' | 'l' | None     日字 (initial j-): j kept, or j -> l
  rewrite(chars, syls, zq, jl) -> syllables, one per character
  accent_desc(zq, jl)          -> the accent words the model was trained with, e.g. '腔調：偏漳、日字讀j'
Only character-conditioned changes: be2 of 買 becomes bue2, be2 of 馬 does not."""
import re
E_CLASS = {'買': 'be2', '賣': 'be7', '濟': 'tse7', '細': 'se3', '底': 'te2', '雞': 'ke1', '八': 'peh4', '會': 'e7', '鞋': 'e5', '街': 'ke1', '洗': 'se2',
           '題': 'te5', '矮': 'e2', '初': 'tshe1', '批': 'phe1', '溪': 'khe1', '袂': 'be7', '替': 'the3', '節': 'tseh4', '藝': 'ge7'}


def _ue(s):                                       # be2 -> bue2, peh4 -> pueh4, e7 -> ue7
    m = re.fullmatch(r'([a-z]*?)e(h?)(\d)', s); return f'{m[1]}ue{m[2]}{m[3]}' if m else s


def _e(s):
    m = re.fullmatch(r'([a-z]*?)ue(h?)(\d)', s); return f'{m[1]}e{m[2]}{m[3]}' if m else s


def rewrite(chars, syls, zq=None, jl=None):
    """chars, syls: one syllable per character.  -> syllables"""
    out = []
    for c, s in zip(chars, syls):
        if zq and c in E_CLASS and _e(s) == E_CLASS[c]:
            s = _e(s) if zq == '漳' else _ue(_e(s))
        if jl == 'l' and s.startswith('j'):
            s = 'l' + s[1:]
        out.append(s)
    return out


def accent_desc(zq=None, jl=None):
    w = ([{'漳': '偏漳', '泉': '偏泉'}[zq]] if zq else []) + ([{'j': '日字讀j', 'l': '日字讀l'}[jl]] if jl else [])
    return '腔調：' + '、'.join(w) if w else None
