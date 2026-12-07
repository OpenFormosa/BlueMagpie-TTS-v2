#!/usr/bin/env python3
"""Which syllables of a Taiwanese sentence are said with their sandhi tone: a small bidirectional GRU over characters and syllables.
  TGPred()(chars, syls, end) -> [bool] per syllable (the last syllable of a sentence is never marked)
  hyphenate(syls, marks) -> Tai-lo with sandhi hyphens, for {台:...}"""
import json, re, sys
from pathlib import Path
import numpy as np, torch
HERE = Path(__file__).resolve().parent; M = Path(__import__('os').environ.get('AF_BUNDLE', HERE.parent / 'assets/BlueMagpie-TTS-v2')) / 'tg_pred.pt'; HAN = re.compile(r'[㐀-鿿]'); SPLIT = re.compile(r'[，、；：,;:！？!?。.…]')


class Net(torch.nn.Module):
    def __init__(self, nc, ns):
        super().__init__(); self.c = torch.nn.Embedding(nc, 128); self.s = torch.nn.Embedding(ns, 128); self.g = torch.nn.GRU(257, 256, 2, batch_first=True, bidirectional=True, dropout=0.2); self.o = torch.nn.Linear(512, 1)

    def forward(self, c, s, e):
        return self.o(self.g(torch.cat([self.c(c), self.s(s), e[..., None]], -1))[0])[..., 0]



class TGPred:
    def __init__(self, device='cpu'):
        ck = torch.load(M, map_location='cpu'); self.cv, self.sv = ck['cv'], ck['sv']; self.net = Net(len(self.cv) + 1, len(self.sv) + 1); self.net.load_state_dict(ck['model']); self.net.to(device).eval(); self.dev = device

    def __call__(self, chars, syls, end=None):
        if len(chars) != len(syls) or not syls:
            return [False] * len(syls)
        C = torch.tensor([[self.cv.get(x, 0) for x in chars]], device=self.dev); S = torch.tensor([[self.sv.get(x, 0) for x in syls]], device=self.dev); E = torch.tensor([end or [0] * len(syls)], dtype=torch.float32, device=self.dev)
        with torch.inference_mode():
            p = (self.net(C, S, E)[0] > 0).tolist()
        p[-1] = False; return [bool(x) and not (end and end[i]) for i, x in enumerate(p)]


def hyphenate(syls, marks):
    return ''.join(s + ('-' if m and i + 1 < len(syls) else ' ') for i, (s, m) in enumerate(zip(syls, marks))).strip()

