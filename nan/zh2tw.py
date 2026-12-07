#!/usr/bin/env python3
"""Mandarin sentence -> written Taiwanese (Han characters as written in Taiwanese), by an instruction-following LLM with retrieved
in-context examples.  The engine (renderer-v5/engine.py, Engine.tw_text) uses it for `[台語]` + Mandarin text: first the table
tables/zh2tw.json of the bundle, then -- when ZH2TW_URL points at an OpenAI-compatible server (nan/zh2tw_serve.sh) -- the server.
Examples: AF_ZH2TW_EXAMPLES = a JSON-lines file of {"zh": Mandarin, "tw": written Taiwanese} pairs; the 16 nearest by shared character
bigrams are put in front of each request.  Without examples the request carries the instruction only."""
import json, math, os, re
from collections import Counter, defaultdict
HAN = re.compile(r'[\u3400-\u9fff\U00020000-\U0003ffff]')
SYS = ('你是臺灣閩南語（臺語）的母語者，也是臺語辭典的編輯。使用者給你一句華語，請把它改寫成道地的臺語說法，用臺語推薦用字的臺文漢字書寫'
       '（例如：的→的／个、不→毋／無／袂、在→佇／咧、了→矣、這個→這个、他們→𪜶、我們→阮／咱、什麼→啥物、很→真／誠、吃→食、喝→啉、漂亮→媠、小孩→囡仔、現在→這馬、今天→今仔日）。'
       '要用臺語的詞彙和語序，不要逐字照搬華語；人名、地名、專有名詞照原樣。只輸出那一句臺文，不要羅馬字、不要解釋、不要引號。')


def bigrams(s):
    c = HAN.findall(s); return set(a + b for a, b in zip(c, c[1:])) | set(c)


class Examples:
    def __init__(self, path=None, hints=False):
        path = path or os.environ.get('AF_ZH2TW_EXAMPLES'); self.pairs = []
        if path and os.path.exists(path):
            seen = set()
            for l in open(path, encoding='utf-8'):
                r = json.loads(l)
                if r.get('zh') and r.get('tw') and (r['zh'], r['tw']) not in seen:
                    seen.add((r['zh'], r['tw'])); self.pairs.append((r['zh'], r['tw']))
        self.index = defaultdict(list); df = Counter()
        for k, (zh, _) in enumerate(self.pairs):
            for g in bigrams(zh):
                self.index[g].append(k); df[g] += 1
        self.idf = {g: math.log(len(self.pairs) / n) for g, n in df.items()}

    def near(self, zh, k=16):
        sc = Counter()
        for g in bigrams(zh):
            w = self.idf.get(g, 0.0) * (2.0 if len(g) == 2 else 0.5)
            for j in self.index.get(g, ()):
                sc[j] += w
        best = sorted(sc, key=lambda j: -sc[j] / (8 + len(self.pairs[j][0])) ** 0.5)[:k]
        return [self.pairs[j] for j in reversed(best)]

    def messages(self, zh, k=16):
        m = [{'role': 'system', 'content': SYS}]
        for a, b in self.near(zh, k):
            m += [{'role': 'user', 'content': a}, {'role': 'assistant', 'content': b}]
        return m + [{'role': 'user', 'content': zh}]


def clean(t, zh):
    t = t.strip().split('\n')[0].strip().strip('「」"“”'); t = re.sub(r'[（(][^）)]*[）)]', '', t)
    return t if HAN.search(t) and len(t) <= 3 * len(zh) + 8 else zh
