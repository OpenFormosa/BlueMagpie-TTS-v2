#!/usr/bin/env python3
"""Tâi-lô text: the user's spelling (tone marks or tone digits) -> syllables with a tone digit, as the recogniser of tailo.py writes them
('guá kā lí kóng' / 'gua2 ka7 li2 kong2' -> ['gua2', 'ka7', 'li2', 'kong2']); inventory() = the Tâi-lô syllables (without tone)
of the bundle's tables/tailo_syllables.json."""
import json, re, sys, unicodedata
from pathlib import Path
HERE = Path(__file__).resolve().parent
MARK = {'́': '2', '̀': '3', '̂': '5', '̌': '6', '̄': '7', '̍': '8', '̋': '9'}
INITIALS = ['tsh', 'ph', 'th', 'kh', 'ts', 'ng', 'p', 'b', 'm', 't', 'n', 'l', 'k', 'g', 'h', 's', 'j']
SYL = re.compile(r"[a-zA-ZÀ-ɏ̀-ͯⁿ]+[1-9]?")


def syllable(s):
    """one written syllable -> 'base' + tone digit, or None when it is not letters"""
    s = unicodedata.normalize('NFD', s.lower()).replace('͘', 'o').replace('ⁿ', 'nn'); m = re.fullmatch(r'(.*?)([1-9])?', s); s, digit = m.group(1), m.group(2)
    tone = digit or next((MARK[c] for c in s if c in MARK), None); base = ''.join(c for c in s if 'a' <= c <= 'z')
    if not base:
        return None
    return base + (tone or ('4' if base[-1] in 'ptkh' else '1'))


def parse(text):
    """Tâi-lô text -> list of syllables with tone digits (hyphens, spaces and punctuation separate; '--' of the neutral tone is ignored)"""
    return [x for x in (syllable(m.group()) for m in SYL.finditer(unicodedata.normalize('NFD', text))) if x]


def parse_links(text):
    """parse(text) and, for every syllable, whether a single hyphen joins it to the next one (a syllable inside a word that is not its last:
    it always takes its sandhi tone).  '--' (the neutral tone follows), a space or punctuation: not joined."""
    t = unicodedata.normalize('NFD', text); ms = list(SYL.finditer(t)); syl = []; link = []
    for k, m in enumerate(ms):
        x = syllable(m.group())
        if not x:
            if link:
                link[-1] = False
            continue
        syl.append(x); link.append(k + 1 < len(ms) and t[m.end():ms[k + 1].start()] == '-' and bool(syllable(ms[k + 1].group())))
    return syl, link


def split(syl):
    """'tshiann2' -> ('tsh', 'iann', '2'); syllabic m / ng: ('', 'ng', tone), ('h', 'ng', tone)"""
    base, tone = (syl[:-1], syl[-1]) if syl[-1].isdigit() else (syl, '')
    for i in INITIALS:
        if base.startswith(i) and len(base) > len(i):
            return i, base[len(i):], tone
    return '', base, tone


def inventory():
    return json.loads((HERE / 'models/tailo_syllables.json').read_text())
