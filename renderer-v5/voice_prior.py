#!/usr/bin/env python3
"""Voice prior: a concrete speaker embedding for requests that come without reference audio.

Without a reference the renderer has to invent the voice inside the flow; what comes out is an averaged voice (outputs of
different utterances are far more alike than real speakers are) that can drift inside an utterance.  This model samples a
CAM++ embedding e ~ p(e | description style vector) (or p(e) without a description) by flow matching in the 192-d embedding
space; the renderer and the timing model then always run with an embedding -- their best-trained, most stable mode -- and
the embedding can be kept to get the same voice again.

  train:  voice_prior.py train --outdir runs/vprior-a [--steps 20000 --batch 2048]        (one GPU; reads only the style / embedding caches)
  use:    load_prior(path, device).sample(style [B,2,1536] or None, n, seed, guidance=1.5, steps=32) -> [n,192] L2-normalised"""
import argparse, json, math, os, sys, time
from pathlib import Path

import numpy as np
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'renderer-v2'))
from common import DATA, N_TRAIN  # noqa: E402

PART, SCALE = 20000, math.sqrt(192.0)                   # embeddings are unit vectors: x sqrt(192) gives unit variance per dimension


class Block(nn.Module):
    def __init__(self, w):
        super().__init__()
        self.norm = nn.LayerNorm(w); self.a = nn.Linear(w, 2 * w); self.b = nn.Linear(2 * w, w); self.c = nn.Linear(w, 2 * w)
        nn.init.zeros_(self.b.weight); nn.init.zeros_(self.b.bias)

    def forward(self, h, g):
        scale, shift = self.c(g).chunk(2, -1)
        return h + self.b(torch.nn.functional.silu(self.a(self.norm(h) * (1 + scale) + shift)))


class VoicePrior(nn.Module):
    def __init__(self, width=1024, depth=8):
        super().__init__()
        self.width = width
        self.inp = nn.Linear(192, width); self.out = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 192))
        self.time = nn.Sequential(nn.Linear(64, width), nn.SiLU(), nn.Linear(width, width))
        self.style = nn.Sequential(nn.LayerNorm(3072), nn.Linear(3072, width), nn.SiLU(), nn.Linear(width, width))
        self.null = nn.Parameter(torch.randn(width) * 0.02)
        self.blocks = nn.ModuleList(Block(width) for _ in range(depth))

    def forward(self, x, t, style, has):
        f = torch.exp(torch.arange(32, device=x.device) * (-math.log(1000.0) / 31)); ph = t[:, None] * 1000 * f[None]
        g = self.time(torch.cat([ph.sin(), ph.cos()], -1)) + torch.where(has[:, None], self.style(style.reshape(len(x), -1).float()), self.null.expand(len(x), -1))
        h = self.inp(x)
        for b in self.blocks:
            h = b(h, g)
        return self.out(h)

    def loss(self, e, style, has):
        x1 = e.float() * SCALE; x0 = torch.randn_like(x1); t = torch.sigmoid(torch.randn(len(x1), device=x1.device))
        xt = (1 - t[:, None]) * x0 + t[:, None] * x1
        return ((self(xt, t, style, has) - (x1 - x0)) ** 2).mean()

    @torch.no_grad()
    def sample(self, style=None, n=1, seed=0, guidance=1.5, steps=32, temperature=1.0):
        """temperature < 1 starts from narrower noise: voices closer to the typical ones (cleaner, less diverse)"""
        dev = self.null.device; g = torch.Generator(device=dev).manual_seed(seed)
        x = torch.randn(n, 192, device=dev, generator=g) * temperature
        has = torch.full((n,), style is not None, device=dev)
        style = style.expand(n, -1, -1) if style is not None else torch.zeros(n, 2, 1536, device=dev)
        for k in range(steps):
            t = torch.full((n,), k / steps, device=dev)
            v = self(x, t, style, has)
            if guidance != 1.0 and has.any():
                u = self(x, t, style, torch.zeros_like(has)); v = u + guidance * (v - u)
            x = x + v / steps
        return torch.nn.functional.normalize(x, dim=-1)


def load_prior(path, device):
    ck = torch.load(path, map_location='cpu', weights_only=True)
    m = VoicePrior(**ck['config']); m.load_state_dict(ck['ema']); return m.eval().requires_grad_(False).to(device)


class Batches(torch.utils.data.Dataset):
    """item = one batch: rows of a few random parts that have a description and a usable embedding of their own window"""
    def __init__(self, batch, steps, seed, parts_per_batch=8):
        self.batch, self.steps, self.seed, self.k = batch, steps, seed, parts_per_batch; self.emb = None

    def __len__(self):
        return self.steps

    def __getitem__(self, i):
        if self.emb is None:
            self.emb = np.load(DATA / 'spk_emb.f16.npy', mmap_mode='r'); self.ok = np.load(DATA / 'spk_ok.npy'); self.cache = {}
        rng = np.random.default_rng([self.seed, i]); es, ss = [], []
        for a in rng.choice(N_TRAIN // PART, self.k, replace=False) * PART:
            if a not in self.cache:
                d = DATA / 'lm' / f'part-{a:08d}'
                self.cache[a] = (np.flatnonzero(np.load(d / 'index.npy')[:, 0] & self.ok[a:a + PART]), np.load(d / 'style.f16.npy', mmap_mode='r'))
                if len(self.cache) > 64:
                    self.cache.pop(next(iter(self.cache)))
            rows, style = self.cache[a]
            r = np.sort(rng.choice(rows, self.batch // self.k, replace=False))
            ss.append(np.asarray(style[r])); es.append(np.asarray(self.emb[a + r]))
        return torch.from_numpy(np.concatenate(es)), torch.from_numpy(np.concatenate(ss))


def train(a):
    dev = torch.device('cuda:0'); torch.manual_seed(a.seed)
    run = Path(a.outdir); run.mkdir(parents=True, exist_ok=True)
    config = dict(width=a.width, depth=a.depth); model = VoicePrior(**config).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(0.9, 0.99), weight_decay=0.01)
    ema = {k: v.detach().clone() for k, v in model.state_dict().items()}
    loader = torch.utils.data.DataLoader(Batches(a.batch, a.steps, a.seed), batch_size=None, shuffle=False, num_workers=a.workers, prefetch_factor=4, pin_memory=True)
    factor = lambda s: (s + 1) / 500 if s < 500 else 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * (s - 500) / max(1, a.steps - 500)))
    log = (run / 'train.jsonl').open('a'); t0 = time.time(); acc = 0.0
    for step, (e, style) in enumerate(loader):
        e, style = e.to(dev), style.to(dev)
        has = torch.rand(len(e), device=dev) >= a.p_uncond
        for g in opt.param_groups:
            g['lr'] = a.lr * factor(step)
        loss = model.loss(e, style, has)
        opt.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        with torch.no_grad():
            for k, v in model.state_dict().items():
                ema[k].lerp_(v, 1 - a.ema)
        acc += float(loss)
        if (step + 1) % 100 == 0:
            row = dict(step=step + 1, loss=round(acc / 100, 4), steps_per_s=round(100 / (time.time() - t0), 2)); print(json.dumps(row), flush=True)
            log.write(json.dumps(row) + '\n'); log.flush(); t0 = time.time(); acc = 0.0
        if (step + 1) % a.save_every == 0 or step + 1 == a.steps:
            tmp = run / 'tmp.pt'; torch.save(dict(step=step + 1, ema=ema, config=config, args=vars(a)), tmp); os.replace(tmp, run / f'step-{step + 1:06d}.pt')
    print('finished', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('mode', choices=['train'])
    ap.add_argument('--outdir', required=True); ap.add_argument('--steps', type=int, default=20000); ap.add_argument('--batch', type=int, default=2048)
    ap.add_argument('--lr', type=float, default=3e-4); ap.add_argument('--ema', type=float, default=0.999); ap.add_argument('--seed', type=int, default=20261114)
    ap.add_argument('--workers', type=int, default=24); ap.add_argument('--width', type=int, default=1024); ap.add_argument('--depth', type=int, default=8)
    ap.add_argument('--p-uncond', type=float, default=0.15); ap.add_argument('--save-every', type=int, default=5000)
    train(ap.parse_args())
