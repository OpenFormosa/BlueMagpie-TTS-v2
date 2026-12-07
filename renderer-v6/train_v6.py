#!/usr/bin/env python3
"""v6 renderer = v4d + English phones for Mandarin-English code-switching.  Generated from renderer-v5/train_v4d.py by a patch script.

Every batch mixes Mandarin records (cached latents / Barbet states, as before) with --n-cs code-switch records (data_v6.py):
their latent target is the semantic-VAE encoding of the real audio and their Barbet states come from the language model, both
computed here on the GPU.  The phone embedding has 39 new rows (model_v6.py).  Warm start: a v4d checkpoint (--init-v4).

--- v4d ---
v4d renderer = v4c + continuation from a known acoustic prefix (model_v4d.py).

A random prefix of the utterance (0.5-4 s, the flow sees 3.9 s back) is given as clean latent through the flow's `known` input and
excluded from the loss; in half of those cases the prefix has no text / timing conditions (an audio prompt whose transcript is
unknown: a reference recording, or the tail of the previous chunk).  Warm start: v4c EMA (--init-v4), `flow.known` zeroed.

--- v4c ---
v4c renderer = v4b + prominence (emphasis) control.

The score encoder already has a `stress` input that the data never used (always 0).  Here it carries a syllable prominence
label derived from the training audio itself: per syllable, z-score inside the utterance of the nucleus energy (log-mel of
the decoded audio) and of the duration residual (vs the corpus mean of its phones);  score = 0.6 zE + 0.4 zD,
label 1 if score > --t1, 2 if > --t2.  In half of the utterances every label is 0, so 0 means "unspecified" and inference
without markup behaves as before; a marked syllable gets 1 or 2 (control.py also lengthens it).
Warm start: v4b EMA (--init-v4), stress rows 1..3 copied from row 0.  Resume is automatic from DIR/latest.pt."""
from safetensors.torch import load_file
import argparse, json, math, os, sys, time
from dataclasses import replace
from pathlib import Path

import torch
import torch.distributed as dist
from torch import nn

sys.path.insert(0, str(Path(__file__).parent)); sys.path.insert(0, str(Path(__file__).parent.parent / 'renderer-v5')); sys.path.insert(0, str(Path(__file__).parent.parent / 'renderer-v4'))
from model_v4 import V2_INIT, SemTarget, build_system_v4, conditions_v2, trainable_state  # noqa: E402
from data_v6 import StepBatches  # noqa: E402
from model_v6 import build_system_v6, enable_rec, with_rec  # noqa: E402
from common import RELEASE  # noqa: E402

from model_v4d import enable_known  # noqa: E402

NEW_PREFIXES = ('score.phone.', 'score.language.', 'flow.rec_in.')


class SemTarget2(SemTarget):
    """also returns the frame energy (log of the summed mel bins, 100 Hz) of the decoded audio"""
    @torch.no_grad()
    def forward(self, latent, mask):
        with torch.autocast('cuda', enabled=False):
            y = self.decode(latent)
            raw = self.feat.logmel(y)
            m = (raw - self.feat.mean) / self.feat.std
            return self.encoder(m) * mask[..., None], torch.logsumexp(raw, -1)


class Renderer(nn.Module):
    def __init__(self, system, p_uncond=0.0, t1=0.7, t2=1.25, p_label_drop=0.5, p_known=0.6, p_known_blind=0.5, rec=False, p_rec_drop=0.15, p_rec_col=0.2):
        super().__init__()
        self.system = system
        self.target = SemTarget2()
        from barbet_speech.checkpoint_adapter import load_release
        lm, _ = load_release(RELEASE, device=str(next(system.parameters()).device)); lm.requires_grad_(False).eval()
        object.__setattr__(self, 'lm', lm)                  # frozen language model for the code-switch prompts; not a submodule (no DDP / checkpoint)
        self.p_uncond, self.t1, self.t2, self.p_label_drop = p_uncond, t1, t2, p_label_drop
        self.p_known, self.p_known_blind = p_known, p_known_blind
        self.rec, self.p_rec_drop, self.p_rec_col = rec, p_rec_drop, p_rec_col          # v6f: recording condition of the target clip
        self.register_buffer('label_share', torch.zeros(3), persistent=False)

    @torch.no_grad()
    def labels(self, batch, energy):
        syl, vowel, dres = batch['syl'], batch['vowel'], batch['dres']; B, T = syl.shape
        e = torch.nn.functional.pad(energy, (0, max(0, T - energy.shape[1])))[:, :T].float()
        if int(syl.max()) < 0:                                   # a batch without a single syllable: no labels
            return torch.zeros_like(syl)
        S = int(syl.max()) + 1; idx = syl.clamp_min(0); inside = (syl >= 0).float(); w = inside * vowel.float()
        add = lambda x: torch.zeros(B, S, device=syl.device).scatter_add_(1, idx, x)
        cnt, cn2 = add(w), add(inside); has = cnt > 0
        em, dm = add(e * w) / cnt.clamp_min(1), add(dres * inside) / cn2.clamp_min(1)
        n = has.sum(1, keepdim=True).clamp_min(1)
        def z(x):
            mu = (x * has).sum(1, keepdim=True) / n
            return (x - mu) / (((x - mu) ** 2 * has).sum(1, keepdim=True) / n).sqrt().clamp_min(1e-3)
        score = 0.6 * z(em) + 0.4 * z(dm)
        lab = ((score > self.t1).long() + (score > self.t2).long()) * has * (n >= 5)
        self.label_share.copy_(torch.stack([((lab == k) & has).sum() for k in range(3)]).float() / has.sum().clamp_min(1))
        lab = lab * (torch.rand(B, 1, device=syl.device) >= self.p_label_drop)
        sa = batch.get('syl_a', syl)                                # --anchor: the cells of a syllable in the control layout (anchor.py); the label was measured on the aligned cells
        return lab.gather(1, sa.clamp_min(0)) * (sa >= 0)

    def prepare(self, batch, labels=True):
        """latent target, conditions and frame mask of a batch (labels=False: every prominence label 0, nothing random)"""
        s = self.system
        mask = batch['latent_mask']
        B, tl = mask.shape; cs = batch['cs_rows']; old = torch.ones(B, dtype=torch.bool, device=mask.device); old[cs] = False
        D = s.flow.latent_dim; target = torch.zeros(B, tl, D, device=mask.device); energy = torch.zeros(B, 2 * tl, device=mask.device)
        if old.any():
            t_, e_ = self.target(batch['cached_latent'][old], mask[old]); energy[old] = e_[:, :2 * tl].float()
            target[old] = t_.float()
        if len(cs):
            with torch.no_grad(), torch.autocast('cuda', enabled=False):
                raw = self.target.feat.logmel(batch['wave'].float())[:, :2 * tl]
                target[cs] = self.target.encoder((raw - self.target.feat.mean) / self.target.feat.std) * mask[cs][..., None]
                energy[cs] = torch.logsumexp(raw, -1)
            with torch.no_grad():
                L = batch['lm_ids'].shape[1]; am = (torch.arange(L, device=mask.device)[None] < batch['lm_len'][:, None]).long()
                h = self.lm.model(input_ids=batch['lm_ids'], attention_mask=am, use_cache=False, return_dict=True).last_hidden_state.float()
                st = h.gather(1, batch['lm_unit'][..., None].expand(-1, -1, h.shape[-1]))
                states = batch['barbet_states'].clone(); states[cs] = st.to(states.dtype); style = batch['style'].clone()
                for k, j in enumerate(cs.tolist()):
                    sh = int(batch['lm_shift'][k])
                    if sh:
                        style[j] = torch.stack([h[k, 1:sh + 1].mean(0), h[k, sh]])
                batch = dict(batch, barbet_states=states, style=style)
        cond = conditions_v2(s, dict(batch, stress=self.labels(batch, energy) if labels else torch.zeros_like(batch['syl'])))
        if self.rec:
            cond = with_rec(cond, batch['rec'], batch['rec_mask'])
        return target, cond, mask

    def forward(self, batch):
        from barbet_speech.training.objectives import flow_matching_loss
        s = self.system
        target, cond, mask = self.prepare(batch)
        B, T = mask.shape; n = mask.sum(1); dev = mask.device           # known prefix: 25..200 frames, at most 60 % of the utterance
        top = torch.minimum(torch.full_like(n, 200), (n * 0.6).long()).clamp_min(25)
        L = (25 + torch.rand(B, device=dev) * (top - 25).float()).long() * ((torch.rand(B, device=dev) < self.p_known) & (n >= 60))
        known = (torch.arange(T, device=dev)[None] < L[:, None]) & mask
        blind = (known & (torch.rand(B, 1, device=dev) < self.p_known_blind))[..., None].to(cond.hard.dtype)
        cond = replace(cond, hard=cond.hard * (1 - blind), context=None if cond.context is None else cond.context * (1 - blind))
        if self.rec:                                  # the whole recording condition unspecified, or single columns of it
            m = cond.rec_mask & (torch.rand(B, 1, device=dev) >= self.p_rec_drop) & (torch.rand(cond.rec_mask.shape, device=dev) >= self.p_rec_col)
            cond = replace(cond, rec_mask=m)
        if self.p_uncond > 0:                         # drop every condition (text, timing, description, speaker) -> full CFG at inference
            keep = torch.rand(mask.shape[0], device=mask.device) >= self.p_uncond
            k = keep[:, None, None].to(cond.hard.dtype)
            cond = replace(cond, hard=cond.hard * k, context=None if cond.context is None else cond.context * k,
                           speaker_mask=cond.speaker_mask & keep, style_mask=cond.style_mask & keep)
            if self.rec:
                cond = replace(cond, rec_mask=cond.rec_mask & keep[:, None])
        loss, info = flow_matching_loss(s.flow, target, cond, mask, known_mask=known)
        return loss, info['valid_count']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--outdir', required=True)
    ap.add_argument('--steps', type=int, default=60000)
    ap.add_argument('--init', default=str(V2_INIT), help='v2 checkpoint to warm start from')
    ap.add_argument('--init-v4', default='', help='v4 checkpoint (EMA weights) to initialise a new run from')
    ap.add_argument('--p-uncond', type=float, default=0.1, help='probability of dropping all conditions of a sample')
    ap.add_argument('--t1', type=float, default=0.7); ap.add_argument('--t2', type=float, default=1.25)
    ap.add_argument('--n-cs', type=int, default=5, help='code-switch records per GPU batch')
    ap.add_argument('--p-known', type=float, default=0.6, help='share of utterances with a known prefix')
    ap.add_argument('--p-known-blind', type=float, default=0.5, help='of those: prefix without text / timing conditions')
    ap.add_argument('--p-label-drop', type=float, default=0.5, help='share of utterances whose prominence labels are all 0 (unspecified)')
    ap.add_argument('--batch', type=int, default=8)
    ap.add_argument('--lr', type=float, default=3e-5, help='peak lr of the warm-started parameters')
    ap.add_argument('--lr-new', type=float, default=2e-4, help='peak lr of the phone and language embeddings')
    ap.add_argument('--warmup', type=int, default=1000)
    ap.add_argument('--ema', type=float, default=0.999)
    ap.add_argument('--seed', type=int, default=20261113)
    ap.add_argument('--workers', type=int, default=5)
    ap.add_argument('--save-every', type=int, default=2500)
    ap.add_argument('--latest-every', type=int, default=1000)
    ap.add_argument('--p-desc', type=float, default=0.85, help='probability of keeping the description prompt')
    ap.add_argument('--p-spk', type=float, default=0.5, help='probability of giving the speaker embedding (0 = description-only phase)')
    ap.add_argument('--cs-name', default='cs_train', help='code-switch manifest data/<name>.jsonl (+ .offsets.npy, .spk.f16.npy)')
    ap.add_argument('--cs-en-boost', type=float, default=0.0, help='draw code-switch records in proportion to 1 + this x their English duration share (needs data/<name>.en.f32.npy)')
    ap.add_argument('--en-stress', action='store_true', help='v6c: 15 more phone rows for English vowels with primary lexical stress (a checkpoint that has them keeps them)')
    ap.add_argument('--rec', action='store_true', help='v6f: recording condition of the clip as an input (data/<cs-name>.rec.f32.npy, rec_cond.py); a checkpoint that has it keeps it')
    ap.add_argument('--p-other', type=float, default=0.0, help='code-switch records: probability of the speaker embedding of another clip of the same speaker')
    ap.add_argument('--p-rec-drop', type=float, default=0.15, help='probability that the recording condition is left unspecified')
    ap.add_argument('--p-rec-col', type=float, default=0.2, help='probability that a single column of it is left unspecified')
    ap.add_argument('--nan-units', type=int, default=0, help='Taiwanese: this many unit symbols as phones (nan/units.py; a checkpoint that has them keeps them)')
    ap.add_argument('--cs-units', type=int, default=0, help='sound units for Mandarin / English (units_cs.py): that many more unit rows after the Taiwanese ones')
    ap.add_argument('--n-unit', type=int, default=0, help='rows of the code-switch table per GPU batch given as unit runs instead of phones (data_v6.UnitStore), taken from the Mandarin share')
    ap.add_argument('--more', default='', help='further tables of the code-switch format, name:rows,name:rows (rows per GPU batch, taken from the Mandarin share)')
    ap.add_argument('--cs2-name', default='', help='a second table of the code-switch format (nan/phone_table.py: Taiwanese phone rows)'); ap.add_argument('--n-cs2', type=int, default=0, help='its rows per GPU batch, taken from the Mandarin share')
    ap.add_argument('--anchor-zh', action='store_true', help='anchors for Mandarin syllables only; English phones keep their aligned boundaries')
    ap.add_argument('--anchor', action='store_true', help='anchor.py: only the edges of characters / English words / pauses are given, the phones inside are spread evenly')
    ap.add_argument('--nan-labels', action='store_true', help='prominence labels on the Taiwanese utterances too (one pseudo-syllable per subtitle character)')
    ap.add_argument('--n-nan', type=int, default=0, help='Taiwanese utterances per GPU batch (nan/data/t2u<units>), taken from the Mandarin share')
    ap.add_argument('--schedule', default='cosine', choices=('cosine', 'const'), help='const: after the warm-up the lr is base x lr_scale of OUTDIR/control.json')
    ap.add_argument('--stop-at', type=int, default=0, help='end this session at this global step (schedule still follows --steps)')
    ap.add_argument('--stop-after', type=int, default=0, help='smoke test: stop after this many steps of this session')
    a = ap.parse_args()
    rank, world = int(os.environ.get('RANK', 0)), int(os.environ.get('WORLD_SIZE', 1))
    local = int(os.environ.get('LOCAL_RANK', 0))
    torch.cuda.set_device(local); dev = torch.device('cuda', local)
    if world > 1:
        dist.init_process_group('nccl')
    torch.manual_seed(a.seed * 1000 + rank); torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
    run = Path(a.outdir); run.mkdir(parents=True, exist_ok=True)
    latest = run / 'latest.pt'
    state = torch.load(latest, map_location='cpu', weights_only=True) if latest.exists() else None
    init4 = (load_file(a.init_v4) if a.init_v4.endswith('.safetensors') else torch.load(a.init_v4, map_location='cpu', weights_only=True)['ema']) if state is None else None      # the release file can be the start
    from model_v6 import build_system_v6 as build_system_any
    system, meta, ext = build_system_any(init4 if state is None else state['model'], dev, stress=a.en_stress, units=a.nan_units + a.cs_units)      # a checkpoint keeps the unit rows it has (model_v6.build_system_v6)
    first = 0 if state is None else state['step']
    if a.rec and not hasattr(system.flow, 'rec_in'):
        st = json.loads((Path(__file__).parent / 'data' / f'{a.cs_name}.rec.json').read_text()); enable_rec(system, st['mean'], st['sd'])
    use_rec = hasattr(system.flow, 'rec_in')
    system.flow.known.weight.requires_grad_(True)
    model = Renderer(system, a.p_uncond, a.t1, a.t2, a.p_label_drop, a.p_known, a.p_known_blind, use_rec, a.p_rec_drop, a.p_rec_col).to(dev)
    del init4
    names = [n for n, p in system.named_parameters() if p.requires_grad]
    params = dict(system.named_parameters())
    new_pref = NEW_PREFIXES
    new = [params[n] for n in names if n.startswith(new_pref)]; old = [params[n] for n in names if not n.startswith(new_pref)]
    opt = torch.optim.AdamW([dict(params=old or [nn.Parameter(torch.zeros(1, device=dev))], lr=a.lr, base=a.lr), dict(params=new, lr=a.lr_new, base=a.lr_new)], betas=(0.8, 0.99), weight_decay=0.0)      # a placeholder keeps the two groups when no old parameter trains
    ema = {n: params[n].detach().clone() for n in names} if rank == 0 else None
    if state is not None:
        opt.load_state_dict(state['optimizer'])
        opt.param_groups[0]['base'], opt.param_groups[1]['base'] = a.lr, a.lr_new          # the arguments decide, not the saved groups
        if rank == 0:
            for n in names:
                ema[n].copy_(state['ema'][n])
    del state
    ddp = nn.parallel.DistributedDataParallel(model, device_ids=[local], broadcast_buffers=False) if world > 1 else model

    control = dict(lr_scale=1.0, stop_at=a.stop_at)

    def read_control():                                   # OUTDIR/control.json {"lr_scale": x, "stop_at": step}: read by every rank every 50 steps,
        try:                                              # so a stop must be announced at least 50 steps ahead (watch_v6b.py gives 300)
            control.update(json.loads((run / 'control.json').read_text()))
        except (OSError, ValueError):
            pass

    def factor(step):
        if step < a.warmup:
            return (step + 1) / a.warmup
        if a.schedule == 'const':
            return control['lr_scale']
        return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, (step - a.warmup) / max(1, a.steps - a.warmup))))

    data = StepBatches(meta['phone_vocabulary'], ext, rank, world, a.batch, a.seed, first, a.steps, a.p_desc, a.p_spk, a.n_cs, a.cs_name, a.cs_en_boost, a.p_other, use_rec, a.n_nan, a.nan_units, a.nan_labels, 'zh' if a.anchor_zh else a.anchor, a.n_unit, a.cs_units)
    data.cs2_name, data.n_cs2 = a.cs2_name, a.n_cs2 if a.cs2_name else 0
    data.more = [[x.split(':')[0], int(x.split(':')[1]), None] for x in a.more.split(',') if x]
    loader = torch.utils.data.DataLoader(data, batch_size=None, shuffle=False, num_workers=a.workers, prefetch_factor=6,
                                         persistent_workers=True, multiprocessing_context='spawn', pin_memory=True)
    if rank == 0:
        print(json.dumps(dict(world=world, batch=a.batch, global_batch=world * a.batch, first=first, steps=a.steps,
                              trainable=sum(params[n].numel() for n in names), new=sum(p.numel() for p in new),
                              steps_per_epoch=data.per_epoch)), flush=True)
        log = (run / 'train.jsonl').open('a')
    t0 = time.time(); window = [0.0, 0, 0.0, 0]; wait = time.time(); stats = torch.zeros(4)

    def save(path, full):
        payload = dict(step=step + 1, model=trainable_state(system), ema={**trainable_state(system), **ema}, args=vars(a))
        if full:
            payload['optimizer'] = opt.state_dict()
        tmp = Path(str(path) + '.tmp'); torch.save(payload, tmp); os.replace(tmp, path)

    for step, batch in zip(range(first, a.steps), loader):
        waited = time.time() - wait
        skipped = batch.pop('skipped'); assert batch.pop('step') == step
        batch = {k: v.to(dev, non_blocking=True) for k, v in batch.items()}
        if step % 50 == 0:
            read_control()
        for g in opt.param_groups:
            g['lr'] = g['base'] * factor(step)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            loss, count = ddp(batch)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        grad = nn.utils.clip_grad_norm_(old + new, 1.0)
        opt.step()
        if not torch.isfinite(loss):
            raise RuntimeError(f'non-finite loss at step {step}')
        if rank == 0:
            with torch.no_grad():
                for n in names:
                    ema[n].lerp_(params[n].detach(), 1 - a.ema)
            window[0] += float(loss); window[1] += 1; window[2] += waited; window[3] += skipped
            stats += torch.tensor([float(batch['style_mask'].float().mean()), float(batch['spk_mask'].float().mean()), float(grad), batch['latent_mask'].shape[1]])
            if (step + 1) % 50 == 0 or step == first:
                row = dict(step=step + 1, loss=round(window[0] / window[1], 5), steps_per_s=round(window[1] / (time.time() - t0), 3),
                           data_wait=round(window[2] / window[1], 3), lr=opt.param_groups[0]['lr'], grad_norm=round(float(stats[2]) / window[1], 3),
                           desc=round(float(stats[0]) / window[1], 3), spk=round(float(stats[1]) / window[1], 3), frames=round(float(stats[3]) / window[1]),
                           skipped=window[3], mem_gb=round(torch.cuda.max_memory_allocated() / 2 ** 30, 1),
                           labels=[round(float(x), 4) for x in model.label_share],
                           stress_gap=round(float((system.score.stress.weight[1:3] - system.score.stress.weight[:1]).norm()), 4),
                           known_norm=round(float(system.flow.known.weight.norm()), 4))
                print(json.dumps(row), flush=True); log.write(json.dumps(row) + '\n'); log.flush()
                t0 = time.time(); window = [0.0, 0, 0.0, 0]; stats.zero_()
            if (step + 1) % a.save_every == 0 or step + 1 == a.steps:
                save(run / f'step-{step + 1:06d}.pt', False)
            if (step + 1) % a.latest_every == 0 or step + 1 == a.steps or step + 1 == control['stop_at']:
                save(latest, True)
        wait = time.time()
        if (a.stop_after and step + 1 - first >= a.stop_after) or step + 1 == control['stop_at']:
            break
    if rank == 0:
        print('finished at step', step + 1, flush=True)
    if world > 1:
        dist.barrier(); dist.destroy_process_group()
    os._exit(0)


if __name__ == '__main__':
    main()
