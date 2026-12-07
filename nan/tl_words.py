#!/usr/bin/env python3
"""Which Taiwanese syllables sit INSIDE a word (not its last syllable: the sandhi tone is certain there; tl_phones.ROW_S)?
Hand-written Tâi-lô says it with hyphens (tailo_text.parse_links).  For Han text without Tâi-lô a word list (bundle: tables/tl_words.json,
{word: '110'}, 1 = joined to the next syllable), built from hyphen-joined words of hand-transcribed text; longest match, left to right.
  Linker()(chars) -> [bool] per character"""
import json, re, sys
from collections import Counter
from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
from tailo_text import parse_links  # noqa: E402
TABLE = HERE / 'models/tl_words.json'; HAN = re.compile(r'[㐀-鿿\U00020000-\U0003ffff]'); LONGEST = 6


class Linker:
    def __init__(self, path=TABLE):
        self.w = json.loads(Path(path).read_text())

    def __call__(self, chars):
        n = len(chars); out = [False] * n; i = 0
        while i < n:
            for m in range(min(LONGEST, n - i), 1, -1):
                p = self.w.get(''.join(chars[i:i + m]))
                if p:
                    out[i:i + m] = [c == '1' for c in p]; i += m; break
            else:
                i += 1
        return out


def runs(ch, link):
    """-> [(first, end)] maximal stretches joined by hyphens (single characters too)"""
    out = []; a = 0
    for k in range(len(ch)):
        if not link[k]:
            out.append((a, k + 1)); a = k + 1
    return out
