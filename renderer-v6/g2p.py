#!/usr/bin/env python3
"""Letter-to-phone model for English words that CMUdict and the rules of english.py do not cover (brand names, people: TikTok, Elon ...).

A small transformer trained on CMUdict itself: letters -> ARPAbet phones, the vowel with primary stress carries the digit 1 (the
symbols of english_stress.py).  No package is installed for it.
  run_synth.sh ../renderer-v6/g2p.py train [--steps 30000]        -> models/g2p.pt  (2,000 dictionary words held out; accuracy printed)
  run_synth.sh ../renderer-v6/g2p.py words <in.json> <out.json> [k=4]   list of words -> {word: [[phones], ...]} best first (n-best by beam search)
  g2p.py say TikTok Uniqlo                                         CPU is enough for a few words
G2P(path).nbest(word, k) is what the engine uses for a word it has never seen."""
import json, math, random, re, sys
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from english import VOWELS  # noqa: E402

CHARS = ['<pad>'] + list("abcdefghijklmnopqrstuvwxyz'")
CONS = ['B', 'CH', 'D', 'DH', 'F', 'G', 'HH', 'JH', 'K', 'L', 'M', 'N', 'NG', 'P', 'R', 'S', 'SH', 'T', 'TH', 'V', 'W', 'Y', 'Z', 'ZH']
PHONES = ['<pad>', '<s>', '</s>'] + CONS + sorted(VOWELS) + [v + '1' for v in sorted(VOWELS)]
C2I = {c: i for i, c in enumerate(CHARS)}; P2I = {p: i for i, p in enumerate(PHONES)}
MODEL = HERE / 'models/g2p.pt'


def entries(path=HERE / 'models/cmudict.dict'):
    out = []
    for line in open(path, encoding='utf-8'):
        p = line.split('#')[0].split()
        if len(p) > 1 and '(' not in p[0] and re.fullmatch(r"[a-z][a-z']*", p[0]):
            ph = [x[:-1] + '1' if x.endswith('1') else re.sub(r'\d', '', x) for x in p[1:]]
            if all(x in P2I for x in ph):
                out.append((p[0], ph))
    return out


class Net(nn.Module):
    def __init__(self, d=256, layers=4, heads=4, drop=0.1):
        super().__init__()
        self.ce = nn.Embedding(len(CHARS), d, padding_idx=0); self.pe = nn.Embedding(len(PHONES), d, padding_idx=0)
        self.pos = nn.Embedding(64, d); self.d = d
        self.tf = nn.Transformer(d, heads, layers, layers, 4 * d, drop, batch_first=True, norm_first=True)
        self.out = nn.Linear(d, len(PHONES))

    def encode(self, x):
        pos = torch.arange(x.shape[1], device=x.device)
        return self.tf.encoder(self.ce(x) * math.sqrt(self.d) + self.pos(pos), src_key_padding_mask=x == 0)

    def decode(self, mem, xmask, y):
        pos = torch.arange(y.shape[1], device=y.device)
        causal = torch.triu(torch.ones(y.shape[1], y.shape[1], dtype=torch.bool, device=y.device), 1)
        return self.out(self.tf.decoder(self.pe(y) * math.sqrt(self.d) + self.pos(pos), mem, tgt_mask=causal, tgt_key_padding_mask=y == 0,
                                        memory_key_padding_mask=xmask))

    def forward(self, x, y):
        return self.decode(self.encode(x), x == 0, y)


def batch(items, device):
    x = torch.zeros(len(items), max(len(w) for w, _ in items), dtype=torch.long)
    y = torch.zeros(len(items), max(len(p) for _, p in items) + 2, dtype=torch.long)
    for k, (w, p) in enumerate(items):
        x[k, :len(w)] = torch.tensor([C2I[c] for c in w]); ids = [1] + [P2I[q] for q in p] + [2]; y[k, :len(ids)] = torch.tensor(ids)
    return x.to(device), y.to(device)


class G2P:
    def __init__(self, path=MODEL, device='cpu'):
        self.net = Net().to(device).eval(); self.net.load_state_dict(torch.load(path, map_location=device)); self.device = device; self.cache = {}

    @staticmethod
    def letters(word):
        return ''.join(c for c in word.lower() if c in C2I)[:40]

    @torch.no_grad()
    def nbest(self, word, k=4, beam=8, maxlen=48):
        """up to k distinct pronunciations of a word, best first: [(phones, log probability), ...]"""
        w = self.letters(word)
        if not w:
            return []
        if (w, k) in self.cache:
            return self.cache[(w, k)]
        x = torch.tensor([[C2I[c] for c in w]], device=self.device); mem = self.net.encode(x)
        beams = [([1], 0.0)]; done = []
        for _ in range(min(maxlen, 3 * len(w) + 4)):
            y = torch.tensor([b for b, _ in beams], device=self.device)
            lp = F.log_softmax(self.net.decode(mem.expand(len(beams), -1, -1), None, y)[:, -1], -1)
            top = torch.topk(lp, beam, -1); cand = []
            for i, (b, s) in enumerate(beams):
                cand += [(b + [int(t)], s + float(v)) for v, t in zip(top.values[i], top.indices[i])]
            cand.sort(key=lambda c: -c[1]); beams = []
            for b, s in cand[:beam]:
                (done if b[-1] == 2 else beams).append((b, s))
            if not beams or (len(done) >= beam and done and max(s for _, s in beams) < sorted(s for _, s in done)[-min(k, len(done))]):
                break
        done.sort(key=lambda c: -c[1]); out = []
        for b, s in done:
            ph = [PHONES[t] for t in b[1:-1]]
            if ph and all(t > 2 for t in b[1:-1]) and ph not in [o[0] for o in out]:
                out.append((ph, round(s, 3)))
        self.cache[(w, k)] = out[:k]
        return out[:k]


def train(steps, device='cuda'):
    random.seed(20261115); torch.manual_seed(20261115)
    data = entries(); random.shuffle(data); held, data = data[:2000], data[2000:]
    net = Net().to(device); opt = torch.optim.AdamW(net.parameters(), 1e-3, betas=(0.9, 0.98), weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / 1000, 0.5 * (1 + math.cos(math.pi * min(1.0, s / steps)))))
    for step in range(steps):
        x, y = batch(random.sample(data, 512), device)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            logit = net(x, y[:, :-1])
        loss = F.cross_entropy(logit.float().reshape(-1, len(PHONES)), y[:, 1:].reshape(-1), ignore_index=0, label_smoothing=0.1)
        opt.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sched.step()
        if step % 2000 == 0 or step == steps - 1:
            print(f'step {step} loss {float(loss):.4f}', flush=True)
    torch.save(net.state_dict(), MODEL)
    g = G2P(MODEL, device); hit1 = hit4 = nostress = edits = total = 0
    strip = lambda p: [re.sub(r'\d', '', q) for q in p]
    for w, ph in held:
        nb = [p for p, _ in g.nbest(w, 4)]
        hit1 += bool(nb) and nb[0] == ph; hit4 += ph in nb; nostress += bool(nb) and strip(nb[0]) == strip(ph)
        a, b = strip(nb[0]) if nb else [], strip(ph); d = list(range(len(b) + 1))
        for i in range(1, len(a) + 1):
            prev, d[0] = d[0], i
            for j in range(1, len(b) + 1):
                prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (a[i - 1] != b[j - 1]))
        edits += d[-1]; total += len(b)
    print(json.dumps(dict(held=len(held), word_accuracy_top1=round(hit1 / len(held), 4), word_accuracy_top1_ignoring_stress=round(nostress / len(held), 4),
                          in_top4=round(hit4 / len(held), 4), phone_error_rate=round(edits / total, 4))))


if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'train':
        train(int(sys.argv[sys.argv.index('--steps') + 1]) if '--steps' in sys.argv else 30000)
    elif cmd == 'words':
        g = G2P(MODEL, 'cuda' if torch.cuda.is_available() else 'cpu'); k = int(sys.argv[4]) if len(sys.argv) > 4 else 4
        words = json.load(open(sys.argv[2])); out = {}
        for n, w in enumerate(words):
            out[w] = [p for p, _ in g.nbest(w, k)]
            if n % 5000 == 0:
                print(n, len(words), w, out[w][:1], flush=True)
        json.dump(out, open(sys.argv[3], 'w'))
    else:
        g = G2P()
        for w in sys.argv[2:]:
            print(w, ' | '.join(' '.join(p) + f' ({s})' for p, s in g.nbest(w, 4)))
