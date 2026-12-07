#!/usr/bin/env python3
"""DDP training of the v7 timing model (timing_v7.py: stressed English vowels + tempo condition).
Generated from train_timing_v6.py by a patch script (STATUS 2026-11-15).  Every item carries the tempo features of its own durations,
given to the model with probability --p-tempo.  Every batch mixes Mandarin records with --n-cs code-switch
records (data/cs_train.jsonl); the Barbet states of those are computed on the GPU.  torchrun via launch.sh; resume from OUT/latest.pt.
  --outdir DIR  --steps N  --batch B (per GPU)"""
import argparse, json, math, os, sys, time
from pathlib import Path
import torch
import torch.distributed as dist
from torch import nn
sys.path.insert(0, str(Path(__file__).parent)); sys.path.insert(0, str(Path(__file__).parent.parent / 'renderer-v5')); sys.path.insert(0, str(Path(__file__).parent.parent / 'renderer-v2'))
import numpy as np  # noqa: E402
import timing  # noqa: E402
from timing import vocabulary  # noqa: E402
import timing_v7  # noqa: E402
from timing_v7 import TimingModel7 as TimingModel  # noqa: E402
from english_stress import StressLexicon, restress  # noqa: E402
from common import N_TRAIN, RELEASE, REPO  # noqa: E402
sys.path.insert(0, str(REPO / 'src'))
from data_v6 import CSStore  # noqa: E402
from english import SYMBOLS  # noqa: E402

EXT = timing_v7.vocabulary_v7(); BOS = len(EXT); OLD_BOS = len(vocabulary()); ST = timing_v7.stats(); MU = timing_v7.mu_table(EXT, ST); LEX = None; P_TEMPO = [0.7]


class StepBatches(timing.StepBatches):
    """(batch - n_cs) Mandarin items of timing.Stores (their BOS id moved to the extended vocabulary) + n_cs code-switch items"""
    def __init__(self, rank, world, batch, seed, first, total, n_cs, cs_name='cs_train'):
        super().__init__(rank, world, batch, seed, first, total); self.n_cs, self.cs, self.cs_name = n_cs, None, cs_name

    def cs_item(self, i, rng, c=None):
        global LEX
        LEX = LEX or StressLexicon()
        c = c or self.cs; r = restress(c.row(i), LEX)[0]; iu = c.ids([{'role': 'user', 'content': r['text']}]); ids, shift = iu, 0
        use_desc = bool(r.get('desc')) and rng.random() < 0.85
        if use_desc:
            ids = c.ids([{'role': 'system', 'content': r['desc']}, {'role': 'user', 'content': r['text']}]); shift = len(ids) - len(iu)
        pid, tok, d, p = [BOS], [0], [0.0], [0.0]
        for sym, (s, e), t in zip(r['phones'], r['intervals'], r['tokens']):
            if sym == timing.SIL:
                p[-1] += (e - s) / 160
            else:
                pid.append(EXT[sym]); tok.append(t + shift); d.append(max((e - s) / 160, 1.0)); p.append(0.0)
        tok = np.array(tok); final = np.ones(len(pid), np.int64); final[1:-1] = tok[1:-1] != tok[2:]
        use_spk = r.get('has_spk', True) and rng.random() < 0.5
        return dict(cs=True, ids=np.array(pid), final=final, dur=np.array(d, np.float32), pause=np.array(p, np.float32), tok=tok, lm_ids=np.array(ids), shift=shift,
                    style_mask=use_desc, spk=np.asarray(c.spk[i], np.float32) if use_spk else np.zeros(192, np.float32), spk_mask=use_spk)

    def __getitem__(self, s):
        global EXT, BOS, MU
        if getattr(self, 'tl', False) and len(EXT) != self.n_ext:      # a worker process imports this module anew: the vocabulary with the Taiwanese rows is set here again
            EXT = timing_v7.vocabulary_v8(); BOS = len(EXT); MU = timing_v7.mu_table(EXT, ST)
        step = self.first + s
        if self.stores is None:
            torch.set_num_threads(1); self.stores = timing.Stores(*self.p) if self.batch - self.n_cs - getattr(self, 'n_cs2', 0) > 0 else False; self.cs = CSStore(EXT, 0.85, 0.5, self.cs_name) if self.n_cs else None      # only the tables a batch takes rows from
        epoch, k = divmod(step, self.per_epoch)
        if self.epoch != epoch:
            self.perm = np.random.default_rng([self.seed, epoch]).permutation(N_TRAIN); self.epoch = epoch
        n2 = getattr(self, 'n_cs2', 0)                         # rows of a second table (Taiwanese phone rows), set after construction
        if n2 and getattr(self, 'cs2', None) is None:
            self.cs2 = CSStore(EXT, 0.85, 0.5, self.cs2_name)
        rows = self.perm[k * self.world * self.batch + self.rank + self.world * np.arange(self.batch - self.n_cs - n2)]
        rng = np.random.default_rng([self.seed, step, self.rank]); items = []
        for row in rows.tolist():
            for attempt in range(4):
                try:
                    it = self.stores.item((row + attempt * 7919) % N_TRAIN, rng); it['ids'] = np.where(it['ids'] == OLD_BOS, BOS, it['ids']); items.append(it); break
                except Exception as exc:
                    print(f'[data] step {step} rank {self.rank} row {row}: {exc!r}'[:200], flush=True)
        for _ in range(self.n_cs):
            for attempt in range(4):
                try:
                    items.append(self.cs_item(int(rng.integers(len(self.cs))), rng)); break
                except Exception as exc:
                    print(f'[data] step {step} rank {self.rank} cs: {exc!r}'[:200], flush=True)
        for _ in range(n2):
            for attempt in range(4):
                try:
                    items.append(self.cs_item(int(rng.integers(len(self.cs2))), rng, self.cs2)); break
                except Exception as exc:
                    print(f'[data] step {step} rank {self.rank} cs2: {exc!r}'[:200], flush=True)
        cs = [j for j, i in enumerate(items) if i.get('cs')]
        for i in items:
            if i.get('cs'):
                i['states'] = np.zeros((len(i['ids']), 1536), np.int16); i['style'] = np.zeros((2, 1536), np.float32)
        out = timing.collate(items); n = out['ids'].shape[1]
        out['tempo'] = torch.from_numpy(np.stack([timing_v7.tempo_of_item(i, MU, ST) for i in items])).clamp(-4, 4)
        out['tempo_mask'] = torch.from_numpy(rng.random(len(items)) < getattr(self, 'p_tempo', P_TEMPO[0]))
        out.update(cs_rows=torch.tensor(cs, dtype=torch.long), lm_ids=torch.zeros(len(cs), max([len(items[j]['lm_ids']) for j in cs], default=1), dtype=torch.long),
                   lm_len=torch.zeros(len(cs), dtype=torch.long), lm_tok=torch.zeros(len(cs), n, dtype=torch.long), lm_shift=torch.zeros(len(cs), dtype=torch.long))
        for k2, j in enumerate(cs):
            i = items[j]; out['lm_ids'][k2, :len(i['lm_ids'])] = torch.from_numpy(i['lm_ids']); out['lm_len'][k2] = len(i['lm_ids'])
            out['lm_tok'][k2, :len(i['tok'])] = torch.from_numpy(i['tok']); out['lm_shift'][k2] = i['shift']
        out['step'] = step
        return out


def main():
    global EXT, BOS, MU
    ap = argparse.ArgumentParser()
    ap.add_argument('--outdir', required=True); ap.add_argument('--steps', type=int, default=12000); ap.add_argument('--batch', type=int, default=64)
    ap.add_argument('--lr', type=float, default=4e-4); ap.add_argument('--warmup', type=int, default=500); ap.add_argument('--ema', type=float, default=0.999)
    ap.add_argument('--seed', type=int, default=20261114); ap.add_argument('--workers', type=int, default=12)
    ap.add_argument('--width', type=int, default=384); ap.add_argument('--layers', type=int, default=6); ap.add_argument('--heads', type=int, default=6)
    ap.add_argument('--save-every', type=int, default=2000); ap.add_argument('--stop-after', type=int, default=0)
    ap.add_argument('--n-cs', type=int, default=20, help='code-switch records per GPU batch')
    ap.add_argument('--cs-name', default='cs_train', help='code-switch manifest data/<name>.jsonl')
    ap.add_argument('--p-tempo', type=float, default=0.7, help='probability of giving the tempo features of the record')
    ap.add_argument('--init', default='', help='a new run starts from the EMA weights of this checkpoint')
    ap.add_argument('--tl', action='store_true', help='vocabulary_v8: with the Taiwanese phone rows'); ap.add_argument('--cs2-name', default=''); ap.add_argument('--n-cs2', type=int, default=0, help='rows of a second table per GPU batch (nan/phone_table.py)')
    ap.add_argument('--flow', action='store_true', help='timing_flow.TimingFlow: a sampled (flow-matching) model of durations and pauses instead of the median regression')
    ap.add_argument('--eval', default='', help='checkpoint: no training; fixed batches of --cs-name (use cs_val_v1) and of Mandarin rows -> losses of the EMA weights, one GPU')
    a = ap.parse_args(); P_TEMPO[0] = a.p_tempo
    if a.tl:                                               # the vocabulary with the Taiwanese phone rows (before any worker starts)
        EXT = timing_v7.vocabulary_v8(); BOS = len(EXT); MU = timing_v7.mu_table(EXT, ST)
    rank, world, local = int(os.environ.get('RANK', 0)), int(os.environ.get('WORLD_SIZE', 1)), int(os.environ.get('LOCAL_RANK', 0))
    torch.cuda.set_device(local); dev = torch.device('cuda', local)
    if world > 1:
        dist.init_process_group('nccl')
    torch.manual_seed(a.seed * 1000 + rank)
    run = Path(a.outdir); run.mkdir(parents=True, exist_ok=True); latest = run / 'latest.pt'
    config = dict(d=a.width, layers=a.layers, heads=a.heads)
    if a.flow:
        from timing_flow import TimingFlow
        model = TimingFlow(len(EXT), **config, mu=MU).to(dev)
    else:
        model = TimingModel(len(EXT), **config).to(dev)
    from barbet_speech.checkpoint_adapter import load_release
    lm, _ = load_release(RELEASE, device=str(dev)); lm.requires_grad_(False).eval()
    state = torch.load(latest, map_location='cpu', weights_only=True) if latest.exists() else None
    if state:
        model.load_state_dict(state['model'])
    elif a.init:
        sd = torch.load(a.init, map_location='cpu', weights_only=True)['ema']; w = sd['phone.weight']; new = model.phone.weight.shape[0]
        if w.shape[0] < new:                                # a smaller vocabulary: its rows, new rows around their mean, BOS stays the last row
            g = torch.Generator().manual_seed(0); x = w[:-1].mean(0, keepdim=True) + 0.5 * w[:-1].std() * torch.randn(new - w.shape[0], w.shape[1], generator=g); sd['phone.weight'] = torch.cat([w[:-1], x, w[-1:]])
        for k, v in model.state_dict().items():              # buffers that follow the vocabulary (TimingFlow.mu): the new model's own
            if k in sd and sd[k].shape != v.shape and k != 'phone.weight':
                sd[k] = v
        model.load_state_dict(sd)
    first = state['step'] if state else 0
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(0.9, 0.98), weight_decay=0.01)
    ema = {k: v.detach().clone() for k, v in model.state_dict().items()} if rank == 0 else None
    if state:
        opt.load_state_dict(state['optimizer'])
        if rank == 0:
            ema = {k: v.to(dev) for k, v in state['ema'].items()}
    del state

    class Wrap(nn.Module):
        def __init__(self, m):
            super().__init__(); self.m = m
        def fill(self, b):
            cs = b['cs_rows']
            if len(cs):                                       # Barbet states of the code-switch prompts
                with torch.no_grad():
                    L = b['lm_ids'].shape[1]; am = (torch.arange(L, device=cs.device)[None] < b['lm_len'][:, None]).long()
                    h = lm.model(input_ids=b['lm_ids'], attention_mask=am, use_cache=False, return_dict=True).last_hidden_state.float()
                    st = b['states'].clone(); st[cs] = h.gather(1, b['lm_tok'][..., None].expand(-1, -1, h.shape[-1])).to(st.dtype); style = b['style'].clone()
                    for k, j in enumerate(cs.tolist()):
                        sh = int(b['lm_shift'][k])
                        if sh:
                            style[j] = torch.stack([h[k, 1:sh + 1].mean(0), h[k, sh]])
                    b = dict(b, states=st, style=style)
            return b

        def forward(self, b):
            b = self.fill(b)
            loss, info = self.m.loss(b)
            return loss, torch.stack([info['dur'], info['bce'], info['pause']])
    wrap = Wrap(model)
    if a.eval and a.flow:                                  # sampled plans against the labels: spread inside the utterance, total length, pauses
        ck = torch.load(a.eval, map_location='cpu', weights_only=True); model.load_state_dict(ck['ema']); model.eval(); res = dict(step=ck['step']); mu = torch.as_tensor(MU, dtype=torch.float32, device=dev)
        for kind, n_cs in (('cs', a.batch), ('zh', 0)):
            P_TEMPO[0] = 1.0; data = StepBatches(0, 1, a.batch, 555, 0, 12, n_cs, a.cs_name); loader = torch.utils.data.DataLoader(data, batch_size=None, shuffle=False, num_workers=0)
            out = {T: dict(sd=[], ratio=[], pause=[], corr=[]) for T in (0.0, 0.5, 0.8, 1.0)}; true = dict(sd=[], pause=[])
            with torch.no_grad():
                for batch in loader:
                    batch.pop('step'); b = wrap.fill({k: v.to(dev) for k, v in batch.items()}); m = b['mask'] & (b['ids'] != BOS); cnt = m.sum(1).clamp_min(1)
                    last = b['mask'].sum(1) - 1; rr = torch.arange(len(last), device=dev); tp = b['pause'].clone(); tp[:, 0] = 0; tp[rr, last] = 0
                    def spread(d):
                        r = (d.float().clamp_min(1).log() - mu[b['ids'].clamp_max(len(mu) - 1)]) * m; r = (r - (r.sum(1) / cnt)[:, None]) * m; return r, (r.pow(2).sum(1) / cnt).sqrt().cpu().numpy()
                    rt, st_ = spread(b['dur']); true['sd'].append(st_); true['pause'].append(((tp > 0) & b['mask']).float().sum().item() / m.sum().item())
                    for T in out:
                        g = torch.Generator(device=dev).manual_seed(7); d, p = model.plan(b, temperature=T, generator=g); p[:, 0] = 0; p[rr, last] = 0; rp, sp = spread(d); o = out[T]; o['sd'].append(sp)
                        o['ratio'] += ((d.sum(1) + p.sum(1)).float() / ((b['dur'] * m).sum(1) + tp.sum(1))).tolist(); o['pause'].append(((p > 0) & b['mask']).float().sum().item() / m.sum().item())
                        o['corr'] += [float(np.corrcoef(rt[k][m[k]].cpu().numpy(), rp[k][m[k]].cpu().numpy())[0, 1]) for k in range(len(m)) if m[k].sum() > 5]
            res[kind] = dict(spread_true=round(float(np.concatenate(true['sd']).mean()), 4), pauses_per_phone_true=round(float(np.mean(true['pause'])), 4),
                             **{f'T{T}': dict(spread=round(float(np.concatenate(o['sd']).mean()), 4), plan_over_true=[round(float(x), 3) for x in np.percentile(o['ratio'], [10, 50, 90])],
                                              pauses_per_phone=round(float(np.mean(o['pause'])), 4), corr=round(float(np.nanmean(o['corr'])), 3)) for T, o in out.items()})
        print(json.dumps(res), flush=True); os._exit(0)
    if a.eval:                                             # 24 fixed batches of code-switch validation records, 24 of Mandarin training rows
        import torch.nn.functional as F
        ck = torch.load(a.eval, map_location='cpu', weights_only=True); model.load_state_dict(ck['ema']); model.eval(); res = dict(step=ck['step'])
        for kind, n_cs, pt in (('cs', a.batch, 1.0), ('zh', 0, 1.0), ('cs_notempo', a.batch, 0.0), ('zh_notempo', 0, 0.0)):
            P_TEMPO[0] = pt
            data = StepBatches(0, 1, a.batch, 555, 0, 24, n_cs, a.cs_name)
            loader = torch.utils.data.DataLoader(data, batch_size=None, shuffle=False, num_workers=0); acc = torch.zeros(6); ratio = []; sd = []; mu = torch.as_tensor(MU, dtype=torch.float32, device=dev)
            with torch.no_grad():
                for batch in loader:
                    batch.pop('step'); b = wrap.fill({k: v.to(dev) for k, v in batch.items()}); _, info = model.loss(b); o = model(b).float()
                    en = b['mask'] & (b['ids'] >= OLD_BOS) & (b['ids'] < BOS)
                    d, p = model.plan(b); p[:, 0] = 0; last = b['mask'].sum(1) - 1; rr = torch.arange(len(last), device=last.device); p[rr, last] = 0
                    tp = b['pause'].clone(); tp[:, 0] = 0; tp[rr, last] = 0
                    ratio += ((d.sum(1) + p.sum(1)).float() / ((b['dur'] * (b['ids'] != BOS) * b['mask']).sum(1) + tp.sum(1))).tolist()
                    # spread of the durations inside an utterance, phone by phone against the mean of its phone type: label vs prediction
                    m = b['mask'] & (b['ids'] != BOS); cnt = m.sum(1).clamp_min(1)
                    for name, x in (('true', b['dur'].clamp_min(1).log()), ('pred', o[..., 0])):
                        r = (x - mu[b['ids'].clamp_max(len(mu) - 1)]) * m; r = (r - (r.sum(1) / cnt)[:, None]) * m
                        sd.append((name, (r.pow(2).sum(1) / cnt).sqrt().cpu().numpy()))
                    rt = (b['dur'].clamp_min(1).log() - mu[b['ids'].clamp_max(len(mu) - 1)]); rp = o[..., 0] - mu[b['ids'].clamp_max(len(mu) - 1)]
                    sd.append(('corr', np.array([float(np.corrcoef(rt[k][m[k]].cpu().numpy(), rp[k][m[k]].cpu().numpy())[0, 1]) for k in range(len(m)) if m[k].sum() > 5])))
                    acc += torch.tensor([float(info['dur']), float(info['bce']), float(info['pause']), 1.0,
                                         float((F.l1_loss(o[..., 0], b['dur'].clamp_min(1).log(), reduction='none') * en).sum()), float(en.sum())])
            q = np.percentile(ratio, [10, 50, 90]); res[kind] = dict(dur=float(acc[0] / acc[3]), bce=float(acc[1] / acc[3]), pause=float(acc[2] / acc[3]), dur_en=float(acc[4] / acc[5].clamp_min(1)),
                             plan_over_true=[round(float(x), 3) for x in q], plan_abs_err=round(float(np.mean(np.abs(np.log(ratio)))), 4),
                             spread_true=round(float(np.concatenate([v for n, v in sd if n == 'true']).mean()), 4), spread_pred=round(float(np.concatenate([v for n, v in sd if n == 'pred']).mean()), 4),
                             corr=round(float(np.nanmean(np.concatenate([v for n, v in sd if n == 'corr']))), 3))
        print(json.dumps(res), flush=True); os._exit(0)
    ddp = nn.parallel.DistributedDataParallel(wrap, device_ids=[local]) if world > 1 else wrap
    factor = lambda s: (s + 1) / a.warmup if s < a.warmup else 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * (s - a.warmup) / max(1, a.steps - a.warmup)))
    data = StepBatches(rank, world, a.batch, a.seed, first, a.steps, a.n_cs, a.cs_name); data.cs2_name, data.n_cs2 = a.cs2_name, a.n_cs2 if a.cs2_name else 0; data.tl, data.n_ext = a.tl, len(EXT)
    data.p_tempo = a.p_tempo
    loader = torch.utils.data.DataLoader(data, batch_size=None, shuffle=False, num_workers=a.workers, prefetch_factor=4,
                                         persistent_workers=True, multiprocessing_context='spawn', pin_memory=True)
    if rank == 0:
        print(json.dumps(dict(world=world, batch=a.batch, first=first, steps=a.steps, params=sum(p.numel() for p in model.parameters()))), flush=True)
        log = (run / 'train.jsonl').open('a')
    t0 = time.time(); acc = torch.zeros(4); cnt = 0

    def save(path):
        tmp = Path(str(path) + '.tmp')
        torch.save(dict(step=step + 1, model=model.state_dict(), ema=ema, optimizer=opt.state_dict(), config=config, args=vars(a)), tmp); os.replace(tmp, path)

    for step, batch in zip(range(first, a.steps), loader):
        assert batch.pop('step') == step
        batch = {k: v.to(dev, non_blocking=True) for k, v in batch.items()}
        for g in opt.param_groups:
            g['lr'] = a.lr * factor(step)
        loss, parts = ddp(batch)
        opt.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        if not torch.isfinite(loss):
            raise RuntimeError(f'non-finite loss at step {step}')
        if rank == 0:
            with torch.no_grad():
                for k, v in model.state_dict().items():
                    ema[k].lerp_(v, 1 - a.ema) if v.is_floating_point() else ema[k].copy_(v)
            acc += torch.tensor([float(loss), *parts.tolist()]); cnt += 1
            if (step + 1) % 50 == 0 or step == first:
                row = dict(step=step + 1, loss=round(float(acc[0]) / cnt, 4), dur=round(float(acc[1]) / cnt, 4), bce=round(float(acc[2]) / cnt, 4),
                           pause=round(float(acc[3]) / cnt, 4), steps_per_s=round(cnt / (time.time() - t0), 2), lr=opt.param_groups[0]['lr'], n=batch['ids'].shape[1])
                print(json.dumps(row), flush=True); log.write(json.dumps(row) + '\n'); log.flush(); t0 = time.time(); acc.zero_(); cnt = 0
            if (step + 1) % a.save_every == 0 or step + 1 == a.steps:
                save(run / f'step-{step + 1:06d}.pt'); save(latest)
        if a.stop_after and step + 1 - first >= a.stop_after:
            break
    if rank == 0:
        print('finished at step', step + 1, flush=True)
    if world > 1:
        dist.barrier(); dist.destroy_process_group()
    os._exit(0)


if __name__ == '__main__':
    main()
