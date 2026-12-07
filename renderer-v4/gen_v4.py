#!/usr/bin/env python3
"""Generate the evaluation panel with a v4 renderer checkpoint (semantic-VAE latent; EMA weights, Euler) and a semantic-VAE checkpoint (its decoder).
Copy of renderer-v2/gen_v2.py; extra system <vocoder tag>-oracle = semantic VAE encode -> decode of the original audio (codec ceiling).

The inference path is the real one: Barbet runs on the GPU on the prompt
    <|system|>{voice description}\\n<|user_channel|>{transcript}\\n<|assistant_channel|>
and the reference speaker embedding is CAM++ of *another* validation window of the same speaker (never the target).
Timing is oracle (MFA), as in every earlier renderer evaluation; seeds are the per-case seeds of those evaluations.

systems  <tag>-plain       no description, no reference (the v1 interface)
         <tag>-desc[-gG]   description prompt                      (-gG = classifier-free guidance G against plain)
         <tag>-spk[-gG]    reference speaker embedding only
         <tag>-spkdesc-gG  both
         <tag>-self-gG     description + embedding of the target window itself (oracle upper bound, not cloning)
Windows without a single-speaker description use the plain prompt in the desc systems; windows whose speaker has no
other validation window use no reference in the spk systems (both are flagged in the manifest)."""
import sys
sys.dont_write_bytecode = True
import argparse, hashlib, json, os
from dataclasses import replace
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / 'renderer-v5'))
import watermark as _watermark  # noqa: E402  every model output carries the BlueMagpie watermark
from model_v4 import V2_INIT, build_system_v4, conditions_v2, load_semvae, sample  # noqa: E402
from common import AUDIO_ROOT, DATA, ELIG, G, OLD_RUN, RELEASE, ro  # noqa: E402
from spk import CamPlus  # noqa: E402

EVAL = G / 'renderer-eval/goal6-run'
SEED = 20261029


def validation_speakers():
    """speaker_id -> validation windows (>= 3 s), cached."""
    cache = DATA / 'val_speakers.json'
    if cache.exists():
        return json.loads(cache.read_text())
    out = {}
    with open(ELIG / 'validation.jsonl') as f:
        for line in f:
            r = json.loads(line)
            n = (r['end_sample'] - r['start_sample']) / r['original_sample_rate']
            if r.get('speaker_id') and n >= 3:
                out.setdefault(r['speaker_id'], []).append([r['record_id'], r['relative_audio_path'], r['start_sample'], r['end_sample'], r['channel']])
    tmp = cache.with_suffix(f'.{os.getpid()}.tmp'); tmp.write_text(json.dumps(out)); os.replace(tmp, cache)
    return out


def read16k(path, start, stop, channel):
    y, sr = sf.read(AUDIO_ROOT / path, start=start, stop=stop, dtype='float32', always_2d=True)
    y = y[:, channel]
    return soxr.resample(y, sr, 16000) if sr != 16000 else y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint', required=True, help='train_v4 step-XXXXXX.pt')
    ap.add_argument('--vocoder', required=True, help='train_semvae ema-XXXXXXX.pt (decoder; must share the frozen encoder)')
    ap.add_argument('--panel', default=str(EVAL / 'panel'))
    ap.add_argument('--out', required=True)
    ap.add_argument('--steps', type=int, default=4)
    ap.add_argument('--guidance', default='2.0')
    ap.add_argument('--cfg-all', default='', help='guidance scales against the fully unconditional branch (needs a model trained with --p-uncond): systems *-cG')
    ap.add_argument('--shard', type=int, default=0)
    ap.add_argument('--shards', type=int, default=1)
    ap.add_argument('--weights', default='ema', choices=['ema', 'model'])
    a = ap.parse_args()
    torch.set_num_threads(4)
    dev = torch.device('cuda:0')
    from jinja2 import Environment, StrictUndefined
    from barbet_speech.checkpoint_adapter import load_release
    from barbet_speech.config import load_config
    from barbet_speech.data.manifest import ManifestIndex
    from barbet_speech.training.conditioning import attach_cached_states
    from barbet_speech.training.dataset import make_batch
    from verified_audio_snapshot import VerifiedSnapshotDataset
    from codec_io import load_new
    subset = json.loads((Path(a.panel).parent / 'SUBSET.json').read_text())
    cfg = load_config(subset['runs']['new']['config'])
    panel = Path(a.panel) / 'new'
    cfg.barbet.cached_states = str(panel / 'bindings')
    index = ManifestIndex(panel / 'records.jsonl', index_path=panel / 'records.jsonl.index.sqlite3', readonly=True)
    dataset = VerifiedSnapshotDataset(panel / 'records.jsonl', cfg.paths.data_roots, split='validation', index=index)
    ck = torch.load(a.checkpoint, map_location='cpu', weights_only=True)
    step = ck['step']
    system, meta, _ = build_system_v4(V2_INIT, ck[a.weights], dev)
    del ck
    system.eval().requires_grad_(False)
    vocabulary = meta['phone_vocabulary']
    sem, vstep = load_semvae(a.vocoder, dev); vtag = f'dec{vstep // 1000}k'
    lm, tok = load_release(RELEASE, device='cuda:0'); lm.requires_grad_(False).eval()
    tmpl = Environment(undefined=StrictUndefined).from_string((Path(RELEASE) / 'chat_template.jinja').read_text())
    render = lambda m: tok.encode(tmpl.render(messages=m, add_generation_prompt=True, bos_token='<s>', eos_token='</s>'), add_special_tokens=False).ids
    desc_db, bind_db = ro(DATA / 'desc.sqlite3'), ro(panel / 'bindings/index.sqlite3')
    cam, speakers = CamPlus(4), validation_speakers()
    tag = f'v4-s{step:06d}-{vtag}' + ('' if a.weights == 'ema' else '-raw') + f'-e{a.steps}'
    gs = [float(g) for g in a.guidance.split(',') if g]
    gname = lambda g: f'-g{g:g}'
    specs = [('plain', False, None, 1.0), ('desc', True, None, 1.0), ('spk', False, 'other', 1.0)]
    for g in gs:
        specs += [('desc' + gname(g), True, None, g), ('spk' + gname(g), False, 'other', g), ('spkdesc' + gname(g), True, 'other', g), ('self' + gname(g), True, 'self', g)]
    specs = [s + ('voice',) for s in specs]
    for g in [float(x) for x in a.cfg_all.split(',') if x]:
        specs += [('plain-c%g' % g, False, None, g, 'all'), ('desc-c%g' % g, True, None, g, 'all'), ('spkdesc-c%g' % g, True, 'other', g, 'all'), ('self-c%g' % g, True, 'self', g, 'all')]
    out = Path(a.out)
    for name in [f'{tag}-{s[0]}' for s in specs] + ['original', f'{vtag}-oracle']:
        (out / 'wavs' / name).mkdir(parents=True, exist_ok=True)
    (out / 'manifests').mkdir(parents=True, exist_ok=True)
    rows = []
    for i in range(len(dataset)):
        if i % a.shards != a.shard:
            continue
        batch = make_batch(dataset, [i], vocabulary, 'cpu', system.codec.hop_samples)
        record = batch['records'][0]; rid = record['record_id']
        wav = batch.pop('waveform')
        attach_cached_states(batch, cfg, 'cpu')
        plain = batch['barbet_states'].float()
        original = wav.numpy().reshape(-1).astype(np.float32)
        sf.write(out / 'wavs/original' / f'{rid}.wav', original, 48000, subtype='FLOAT')
        with torch.inference_mode():
            o16 = torch.from_numpy(soxr.resample(original, 48000, 16000)); o16 = torch.nn.functional.pad(o16, (0, -len(o16) % 320))[None].to(dev)
            yo = sem.decode(sem.encode(o16))[0].float().cpu().numpy()
        sf.write(out / 'wavs' / f'{vtag}-oracle' / f'{rid}.wav', _watermark.apply(np.clip(yo, -1, 1)), 16000, subtype='FLOAT')
        # description prompt -> states at the same phone->token map shifted by the system block
        text = record.get('text_normalized') or record['text_original']
        d = desc_db.execute('SELECT text FROM desc WHERE record_id=?', (rid,)).fetchone()
        d = d[0] if d else None
        states_d, style = None, None
        if d:
            iu, idd = render([{'role': 'user', 'content': text}]), render([{'role': 'system', 'content': d}, {'role': 'user', 'content': text}])
            shift = len(idd) - len(iu)
            idx = torch.tensor(json.loads(bind_db.execute('SELECT payload FROM bindings WHERE record_id=?', (rid,)).fetchone()[0])['unit_token_indices'])
            assert idd[shift + 1:] == iu[1:] and len(idx) == plain.shape[1]
            with torch.inference_mode():
                x = torch.tensor([idd], device=dev)
                h = lm.model(input_ids=x, attention_mask=torch.ones_like(x), use_cache=False, return_dict=True).last_hidden_state[0].float()
            states_d = h[shift + idx.to(dev)][None].cpu()
            block = h[1:shift + 1]
            style = torch.stack([block.mean(0), block[-1]])[None].cpu()
        # reference speaker embeddings
        e_self = torch.from_numpy(cam(soxr.resample(original, 48000, 16000)))[None]
        e_other, ref_id = None, None
        cands = [c for c in speakers.get(record.get('speaker_id') or '', []) if c[0] != rid]
        if cands:
            c = min(cands, key=lambda c: hashlib.sha256((rid + c[0]).encode()).hexdigest())
            e_other, ref_id = torch.from_numpy(cam(read16k(*c[1:])))[None], c[0]
        base = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in batch.items()}
        mask = base['latent_mask']
        seed = (SEED + int(rid[:15], 16)) % (2 ** 63)

        def cond_for(use_desc, e):
            b = dict(base)
            use_desc = use_desc and states_d is not None
            b['barbet_states'] = (states_d if use_desc else plain).to(dev)
            b['style'] = (style if use_desc else torch.zeros(1, 2, 1536)).to(dev); b['style_mask'] = torch.tensor([use_desc], device=dev)
            b['spk'] = (e if e is not None else torch.zeros(1, 192)).to(dev); b['spk_mask'] = torch.tensor([e is not None], device=dev)
            return conditions_v2(system, b)

        with torch.inference_mode():                           # float32 ODE, as in every earlier evaluation
            uncond = cond_for(False, None)
            uncond_all = replace(uncond, hard=torch.zeros_like(uncond.hard), context=torch.zeros_like(uncond.context))
            for name, use_desc, ref, g, mode in specs:
                e = {None: None, 'other': e_other, 'self': e_self}[ref]
                cond = cond_for(use_desc, e)
                z = sample(system.flow, cond, mask, a.steps, g, uncond if mode == 'voice' else uncond_all, torch.Generator(device=dev).manual_seed(seed))
                y = sem.decode(z.float())[0].float().cpu().numpy()
                assert np.isfinite(y).all()
                sf.write(out / 'wavs' / f'{tag}-{name}' / f'{rid}.wav', _watermark.apply(np.clip(y, -1, 1)), 16000, subtype='FLOAT')
        rows.append(dict(record_id=rid, description=d, reference_record=ref_id, speaker_id=record.get('speaker_id'), text=text,
                         frames=int(mask.shape[1]), seed=seed))
        print(json.dumps(dict(i=i, record_id=rid[:12], desc=bool(d), ref=bool(ref_id))), flush=True)
    with (out / 'manifests' / f'{tag}.shard-{a.shard}.jsonl').open('w') as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
    print('done', tag, len(rows))


if __name__ == '__main__':
    main()
