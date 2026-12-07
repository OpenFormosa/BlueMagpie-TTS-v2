"""How the numbers of a text are read, decided before the front end sees it (engine.py: control.parse(pre=NumberReader)).

Integers: a head on the frozen Barbet states (num_head.py, reading/models/num_head.pt) chooses between the place-value reading, which the
front end gives by itself (2118 萬 -> 兩千一百一十八), and the digit-by-digit reading (2022 年 -> 二零二二), which is written out here.
Held-out accuracy of the choice 97.1 % against 75.9 % for "place value unless it starts with 0" (STATUS 2026-11-16).
Formats the corpus has too few examples of are read by rule: 3:30 -> 三點半, 9:05 -> 九點零五分, 1/3 -> 三分之一, 11/16 -> 十一月十六號,
3-5 / 3~5 -> 三到五.  Decimals and percentages stay with control.normalise_plain.
  NumberReader(engine)(text) -> text   (the language model is run once per sentence that contains an integer of two or more digits)"""
import re
from pathlib import Path
import torch
HERE = Path(__file__).resolve().parent
CARD = '零一二三四五六七八九'
SENT = re.compile(r'[^。！？!?\n]+[。！？!?\n]*')
INT = re.compile(r'(?<![\d.])\d{2,}(?![\d.%％]|\s*[%％])')


def cardinal(n):
    from num_pairs import cardinal as c
    return c(n)


class Head(torch.nn.Module):
    def __init__(self):
        super().__init__(); self.e = torch.nn.Embedding(9, 32)
        self.net = torch.nn.Sequential(torch.nn.Dropout(0.2), torch.nn.Linear(4 * 1536 + 32, 512), torch.nn.SiLU(), torch.nn.Dropout(0.2), torch.nn.Linear(512, 2))

    def forward(self, x, n):
        return self.net(torch.cat([x, self.e(n)], -1))


class NumberReader:
    def __init__(self, engine, path=HERE / 'models/num_head.pt'):
        import sys
        sys.path.insert(0, str(HERE))
        ck = torch.load(path, map_location='cpu', weights_only=True); self.eng = engine; self.head = Head().to(engine.dev).eval(); self.head.load_state_dict(ck['state'])
        self.mean, self.sd = ck['mean'].to(engine.dev), ck['sd'].to(engine.dev); self.cache = {}

    @staticmethod
    def rules(text):
        def clock(m):
            h, mm = int(m.group(1)), int(m.group(2))
            if h > 24 or mm > 59:
                return m.group()
            return f'{h}點' + ('' if mm == 0 else '半' if mm == 30 else ('零' if mm < 10 else '') + cardinal(mm) + '分')
        def slash(m):
            a, b = int(m.group(1)), int(m.group(2))
            if a < b <= 10 and not re.match(r'\s*[日號]', m.string[m.end():]):
                return f'{cardinal(b)}分之{cardinal(a)}'
            return f'{a}月{b}號' if 1 <= a <= 12 and 1 <= b <= 31 else m.group()
        text = re.sub(r'(?<=\d),(?=\d{3}(?!\d))', '', text)                                   # 2,118 -> 2118
        text = re.sub(r'(?<![\d.:：])(\d{1,2})[:：](\d{2})(?![\d:：])', clock, text)
        text = re.sub(r'(?<![\d./／])(\d{1,2})[/／](\d{1,2})(?![\d/／])\s*[日號]?', slash, text)
        return re.sub(r'(?<![\d.])(\d+)\s*[-~～]\s*(\d+)(?![\d.])', r'\1到\2', text)

    @torch.inference_mode()
    def decide(self, sentence):
        """[(start, end, digit by digit?)] for the integers of two or more digits of one sentence"""
        found = [m for m in INT.finditer(sentence) if not m.group().startswith('0')]
        if not found:
            return []
        e = self.eng; prompt = e.tmpl.render(messages=[{'role': 'user', 'content': sentence}], add_generation_prompt=True, bos_token='<s>', eos_token='</s>')
        off = prompt.index(sentence); enc = e.tok.encode(prompt, add_special_tokens=False); h = e.states(enc.ids); n = len(enc.ids); xs, nd = [], []
        for m in found:
            t = [i for i, (a, b) in enumerate(enc.offsets) if a <= off + m.end() - 1 < b][-1]
            xs.append(h[[t, min(t + 1, n - 1), min(t + 2, n - 1), n - 1]].reshape(-1)); nd.append(min(len(m.group()), 8))
        x = (torch.stack(xs) - self.mean) / self.sd; p = self.head(x, torch.tensor(nd, device=x.device)).softmax(-1)[:, 1].tolist()
        return [(m.start(), m.end(), q > 0.5) for m, q in zip(found, p)]

    def __call__(self, text):
        if not re.search(r'\d', text):
            return text
        if text not in self.cache:
            out = []
            for s in SENT.findall(self.rules(text)):
                for a, b, digits in reversed(self.decide(s)):
                    if digits:
                        s = s[:a] + ''.join(CARD[int(c)] for c in s[a:b]) + s[b:]
                out.append(s)
            self.cache[text] = ''.join(out)
        return self.cache[text]
