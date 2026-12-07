#!/usr/bin/env python3
"""Real inference on the evaluation panel: nothing from the target audio is used.

    transcript --frontend.py (dictionary/G2P + corpus pronunciation statistics)--> phones bound to Barbet tokens
    Barbet on the prompt (<|system|>{description} optional) --> token states + style vector
    timing model (timing.py) --> phone durations and pauses         <-- replaces the MFA alignment of every earlier evaluation
    renderer v4b (4 Euler steps, full-condition guidance) --> semantic-VAE decoder --> 16 kHz audio

systems (tag v5, guidance = --cfg):
    v5-plain | v5-desc | v5-spk | v5-spkdesc     front-end phones + predicted timing, by voice condition (none / description /
                                                 CAM++ of another window of the speaker / both)
    v5m-desc | v5m-spkdesc                       ablation: the phones MFA chose by listening to the target + predicted timing
    v5o-spk  | v5o-spkdesc                       ablation: MFA phones + MFA timing (the earlier 'oracle timing' evaluation)
    <name>-rK                                    K-th extra noise seed of the real systems (--extra-seeds)
Windows without a description use the plain prompt in the desc systems; windows without a reference use none in spk systems."""
import watermark as _watermark  # every model output carries the BlueMagpie watermark
import sys
sys.dont_write_bytecode = True
import argparse, hashlib, json
from dataclasses import replace
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / 'renderer-v4'))
from model_v4 import V2_INIT, build_system_v4, conditions_v2, load_semvae, sample  # noqa: E402
from common import DATA, G, RELEASE, ro  # noqa: E402
from gen_v4 import EVAL, SEED, read16k, validation_speakers  # noqa: E402
from spk import CamPlus  # noqa: E402
from timing import SIL, load_timing, sequence  # noqa: E402


def controls(units, vocab, dev):
    """units = [(symbol, ticks[, stress])] -> the renderer's 100 Hz control batch (same values as data_v2.controls for tick-aligned phones)."""
    d = np.array([u[1] for u in units]); n = int(d.sum())
    unit = np.repeat(np.arange(len(units)), d); j = np.arange(n) - np.repeat(np.cumsum(d) - d, d); D = d[unit]
    sc = np.zeros((n, 8), np.float32)
    sc[:, 0] = (j + .5) / D; sc[:, 1] = (j + .5) * .01; sc[:, 2] = (D - j - .5) * .01; sc[:, 3] = j == D - 1
    t = lambda x, dt=torch.long: torch.as_tensor(x, dtype=dt, device=dev)[None]
    ids = np.array([vocab[u[0]] for u in units]); st = np.array([u[2] if len(u) > 2 else 0 for u in units])
    lang = np.array([3 if u[0].startswith('en_') else 2 if u[0].startswith('nan_') else 1 for u in units])      # language id per unit: 1 zh-TW, 2 nan-TW (sound units), 3 en
    return dict(phones=t(ids[unit]), languages=t(lang[unit]), tones=t(np.zeros(n)), stress=t(st[unit]), scalars=t(sc, torch.float32),
                phone_units=t(unit), control_mask=torch.ones(1, n, dtype=torch.bool, device=dev),
                latent_mask=torch.ones(1, n // 2, dtype=torch.bool, device=dev), barbet_lengths=torch.tensor([len(units)], device=dev))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint', required=True); ap.add_argument('--vocoder', required=True); ap.add_argument('--timing', required=True)
    ap.add_argument('--frontend', required=True, help='frontend.py output for the panel texts')
    ap.add_argument('--panel', default=str(EVAL / 'panel')); ap.add_argument('--out', required=True)
    ap.add_argument('--steps', type=int, default=4); ap.add_argument('--cfg', type=float, default=2.5)
    ap.add_argument('--extra-seeds', type=int, default=0); ap.add_argument('--rate', type=float, default=1.0)
    ap.add_argument('--no-ablations', action='store_true')
    ap.add_argument('--prior', default='', help='voice prior checkpoint: also v5p-plain / v5p-desc (speaker embedding sampled from the prior)')
    ap.add_argument('--prior-guidance', type=float, default=1.5)
    ap.add_argument('--prior-temp', type=float, default=1.0)
    ap.add_argument('--anchored', action='store_true', help='also v5a-plain / v5a-desc: second pass conditioned on the CAM++ embedding of the first-pass output')
    a = ap.parse_args()
    torch.set_num_threads(4); dev = torch.device('cuda:0')
    from jinja2 import Environment, StrictUndefined
    from barbet_speech.checkpoint_adapter import load_release
    from barbet_speech.config import load_config
    from barbet_speech.data.manifest import ManifestIndex
    from barbet_speech.training.dataset import make_batch
    from verified_audio_snapshot import VerifiedSnapshotDataset
    subset = json.loads((Path(a.panel).parent / 'SUBSET.json').read_text())
    cfg = load_config(subset['runs']['new']['config']); panel = Path(a.panel) / 'new'
    index = ManifestIndex(panel / 'records.jsonl', index_path=panel / 'records.jsonl.index.sqlite3', readonly=True)
    dataset = VerifiedSnapshotDataset(panel / 'records.jsonl', cfg.paths.data_roots, split='validation', index=index)
    ck = torch.load(a.checkpoint, map_location='cpu', weights_only=True)
    system, meta, _ = build_system_v4(V2_INIT, ck['ema'], dev); del ck
    system.eval().requires_grad_(False); vocab = meta['phone_vocabulary']
    sem, _ = load_semvae(a.vocoder, dev); tm, _ = load_timing(a.timing, dev)
    lm, tok = load_release(RELEASE, device='cuda:0'); lm.requires_grad_(False).eval()
    tmpl = Environment(undefined=StrictUndefined).from_string((Path(RELEASE) / 'chat_template.jinja').read_text())
    render = lambda m: tok.encode(tmpl.render(messages=m, add_generation_prompt=True, bos_token='<s>', eos_token='</s>'), add_special_tokens=False).ids
    states_of = lambda ids: lm.model(input_ids=torch.tensor([ids], device=dev), attention_mask=torch.ones(1, len(ids), dtype=torch.long, device=dev),
                                     use_cache=False, return_dict=True).last_hidden_state[0].float()
    desc_db, bind_db = ro(DATA / 'desc.sqlite3'), ro(panel / 'bindings/index.sqlite3')
    fe = {json.loads(l)['id']: json.loads(l) for l in open(a.frontend)}
    cam, speakers = CamPlus(4), validation_speakers()
    real = [('plain', False, False), ('desc', True, False), ('spk', False, True), ('spkdesc', True, True)]
    names = [f'v5-{n}' + (f'-r{k}' if k else '') for k in range(a.extra_seeds + 1) for n, _, _ in real]
    if a.anchored:
        names += ['v5a-plain', 'v5a-desc']
    if a.prior:
        from voice_prior import load_prior
        prior = load_prior(a.prior, dev); names += [f'v5p-{n}' + (f'-r{k}' if k else '') for k in range(a.extra_seeds + 1) for n in ('plain', 'desc')]
    if not a.no_ablations:
        names += ['v5m-desc', 'v5m-spkdesc', 'v5o-spk', 'v5o-spkdesc']
    out = Path(a.out)
    for n in names + ['original', 'reference']:
        (out / 'wavs' / n).mkdir(parents=True, exist_ok=True)
    (out / 'manifests').mkdir(parents=True, exist_ok=True)
    rows = []
    for i in range(len(dataset)):
        batch = make_batch(dataset, [i], vocab, 'cpu', system.codec.hop_samples)
        record = batch['records'][0]; rid = record['record_id']
        original = batch.pop('waveform').numpy().reshape(-1).astype(np.float32)
        sf.write(out / 'wavs/original' / f'{rid}.wav', original, 48000, subtype='FLOAT')
        text = record.get('text_normalized') or record['text_original']
        d = desc_db.execute('SELECT text FROM desc WHERE record_id=?', (rid,)).fetchone(); d = d[0] if d else None
        e_ref, ref_id = None, None
        cands = [c for c in speakers.get(record.get('speaker_id') or '', []) if c[0] != rid]
        if cands:
            c = min(cands, key=lambda c: hashlib.sha256((rid + c[0]).encode()).hexdigest())
            y = read16k(*c[1:]); sf.write(out / 'wavs/reference' / f'{rid}.wav', y, 16000, subtype='FLOAT')
            e_ref, ref_id = torch.from_numpy(cam(y))[None].to(dev), c[0]
        seed = (SEED + int(rid[:15], 16)) % (2 ** 63)
        f = fe[rid]
        with torch.inference_mode():
            iu = render([{'role': 'user', 'content': text}]); h = {False: (states_of(iu), 0, None)}
            assert len(iu) == f['n_tokens']
            if d:
                idd = render([{'role': 'system', 'content': d}, {'role': 'user', 'content': text}]); shift = len(idd) - len(iu)
                assert idd[shift + 1:] == iu[1:]
                hd = states_of(idd); block = hd[1:shift + 1]
                h[True] = (hd, shift, torch.stack([block.mean(0), block[-1]])[None])
            # the two phone sources as (symbol, token) with <silence> removed
            src_fe = [(p, w['token']) for w in f['words'] for p in w['phones']]
            idx = json.loads(bind_db.execute('SELECT payload FROM bindings WHERE record_id=?', (rid,)).fetchone()[0])['unit_token_indices']
            src_mfa = [(p, t) for p, t in zip(record['phones'], idx) if p != SIL]
            info = dict(record_id=rid, description=d, reference_record=ref_id, text=text, seed=seed, seconds_original=len(original) / 48000,
                        frontend_matches_mfa=[p for p, _ in src_fe] == [p for p, _ in src_mfa])

            def voice(use_desc, use_spk):
                use_desc = use_desc and d is not None
                hs, shift, style = h[use_desc]; e = use_spk if torch.is_tensor(use_spk) else (e_ref if use_spk else None)
                return hs, shift, dict(style=style if use_desc else torch.zeros(1, 2, 1536, device=dev), style_mask=torch.tensor([use_desc], device=dev),
                                       spk=e if e is not None else torch.zeros(1, 192, device=dev), spk_mask=torch.tensor([e is not None], device=dev))

            def plan(src, use_desc, use_spk):
                """-> renderer units [(symbol, ticks)] and their Barbet states [1,U,1536]"""
                hs, shift, v = voice(use_desc, use_spk)
                phones = [p for p, _ in src]; token = np.array([t for _, t in src]) + shift
                s = sequence(phones, np.ones(len(phones)), token, hs[torch.as_tensor(token, device=dev)].cpu().numpy(), vocab)
                b = dict(ids=torch.as_tensor(s['ids'], device=dev)[None], final=torch.as_tensor(s['final'], device=dev)[None],
                         states=torch.as_tensor(s['states'], device=dev)[None], mask=torch.ones(1, len(s['ids']), dtype=torch.bool, device=dev), **v)
                dur, pause = (x[0].tolist() for x in tm.plan(b, rate=a.rate))
                units, tk = [], []
                if pause[0]:
                    units.append((SIL, pause[0])); tk.append(f['prefix_token'] + shift)
                for k, (p, t) in enumerate(zip(phones, token.tolist()), 1):
                    units.append((p, dur[k])); tk.append(t)
                    if pause[k]:
                        units.append((SIL, pause[k])); tk.append(t)
                if sum(u[1] for u in units) % 2:
                    units[-1] = (units[-1][0], units[-1][1] + 1)
                return units, hs[torch.as_tensor(tk, device=dev)][None], v

            def render_audio(b, name, seeds):
                cond = conditions_v2(system, b)
                nb = dict(b, style_mask=torch.tensor([False], device=dev), spk_mask=torch.tensor([False], device=dev))
                un = conditions_v2(system, nb); un = replace(un, hard=torch.zeros_like(un.hard), context=torch.zeros_like(un.context))
                for k, sd in enumerate(seeds):
                    z = sample(system.flow, cond, b['latent_mask'], a.steps, a.cfg, un, torch.Generator(device=dev).manual_seed(sd))
                    zf = z.float()                         # 3 padded frames: without them the inverse STFT amplifies the last 10-20 ms (a click)
                    y = sem.decode(torch.cat([zf, zf[:, -1:].expand(-1, 3, -1)], 1))[0].float()[:zf.shape[1] * 320].cpu().numpy(); assert np.isfinite(y).all()
                    if not name.endswith('-tmp'):
                        sf.write(out / 'wavs' / (name + (f'-r{k}' if k else '')) / f'{rid}.wav', _watermark.apply(np.clip(y, -1, 1)), 16000, subtype='FLOAT')
                    if k == 0:
                        first = y
                return first

            seeds = [seed + 7919 * k for k in range(a.extra_seeds + 1)]
            for n, use_desc, use_spk in real:
                units, st, v = plan(src_fe, use_desc, use_spk)
                y0 = render_audio(dict(controls(units, vocab, dev), barbet_states=st, **v), f'v5-{n}', seeds)
                if a.anchored and not use_spk:                # self-anchoring: the voice of the first pass becomes the speaker condition
                    e = torch.from_numpy(cam(np.clip(y0, -1, 1)))[None].to(dev)
                    units, st, v = plan(src_fe, use_desc, e)
                    render_audio(dict(controls(units, vocab, dev), barbet_states=st, **v), f'v5a-{n}', seeds[:1])
                if a.prior and not use_spk:                   # voice prior: one sampled embedding per noise seed, description-conditioned when there is one
                    for k, sd in enumerate(seeds):
                        e = prior.sample(h[True][2] if (use_desc and d) else None, 1, sd % (2 ** 31), a.prior_guidance, temperature=a.prior_temp)
                        units, st, v = plan(src_fe, use_desc, e)
                        y = render_audio(dict(controls(units, vocab, dev), barbet_states=st, **v), 'v5p-' + n + '-tmp', [sd])
                        sf.write(out / 'wavs' / (f'v5p-{n}' + (f'-r{k}' if k else '')) / f'{rid}.wav', _watermark.apply(np.clip(y, -1, 1)), 16000, subtype='FLOAT')
                info[f'seconds_{n}'] = sum(u[1] for u in units) / 100; info[f'pauses_{n}'] = sum(u[0] == SIL for u in units)
            if not a.no_ablations:
                for n, use_desc, use_spk in real[1::2]:
                    units, st, v = plan(src_mfa, use_desc, use_spk)
                    render_audio(dict(controls(units, vocab, dev), barbet_states=st, **v), f'v5m-{n}', seeds[:1])
                    info[f'seconds_m_{n}'] = sum(u[1] for u in units) / 100
                base = {k: (x.to(dev) if torch.is_tensor(x) else x) for k, x in batch.items()}
                for n, use_desc, use_spk in real[2:]:
                    hs, shift, v = voice(use_desc, use_spk)
                    st = hs[torch.as_tensor(idx, device=dev) + shift][None]
                    render_audio(dict(base, barbet_states=st, barbet_lengths=torch.tensor([st.shape[1]], device=dev), **v), f'v5o-{n}', seeds[:1])
        rows.append(info)
        print(json.dumps(dict(i=i, id=rid[:12], desc=bool(d), ref=bool(ref_id), orig=round(info['seconds_original'], 2), pred=info['seconds_spkdesc'])), flush=True)
    with (out / 'manifests' / 'v5.jsonl').open('w') as fo:
        for r in rows:
            fo.write(json.dumps(r, ensure_ascii=False) + '\n')
    print('done', len(rows))


if __name__ == '__main__':
    main()
