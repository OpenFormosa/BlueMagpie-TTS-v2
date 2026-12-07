#!/usr/bin/env python3
"""Taiwanese PHONE rows as a table of the code-switch format (renderer-v6/data/<name>.jsonl + side files; data_v6.CSStore reads it as a
second table: train_v6.py --cs2-name <name> --n-cs2 N).
  .venv/bin/python nan/phone_table.py <name> --rows <rows.jsonl> [...] --aligned <aligned.jsonl> [...] [--jobs 96]
rows: {id, audio, samples, han, syl, src} (nan/gold_prep.py); aligned: nan/mfa_nan.py align.  A row becomes
  text    '[台語]' + the Han text; every syllable hangs on the token of its character (one syllable per character where the counts agree,
          in proportion otherwise), a silence on the syllable before it (a leading one on the prompt's prefix)
  phones  the unit-row names of the Tâi-lô symbols (tl_phones.ROW: 'nan_u200' ...), syl_idx = syllable of every phone, tl = the syllables
  spk     CAM++ embedding of the recording itself; no recording condition (NaN), no description
Validation = every 100th row of the example sentences (`<name>_val`)."""
import argparse, json, re, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np, soundfile as sf
HERE = Path(__file__).resolve().parent; G = HERE.parent; D = G / 'renderer-v6/data'
for p in ('renderer-v2', 'renderer-v5'):
    sys.path.insert(0, str(G / p))
sys.path.insert(0, str(HERE))
from tl_phones import ROW  # noqa: E402
TAG = '[台語]'; HAN = re.compile(r'[㐀-鿿\U00020000-\U0003ffff]')


def emb(rows):
    import torch
    torch.set_num_threads(1)
    from spk import CamPlus
    cam = CamPlus(1); out = []
    for i, path in rows:
        try:
            out.append((i, cam(sf.read(path, dtype='float32')[0]).astype(np.float16)))
        except Exception as exc:
            print('spk failed', path, repr(exc)[:100], flush=True)
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('name'); ap.add_argument('--rows', nargs='+', required=True); ap.add_argument('--aligned', nargs='+', required=True); ap.add_argument('--jobs', type=int, default=96)
    ap.add_argument('--val-every', type=int, default=100, help='every N-th kept row goes to <name>_val (0: none)'); ap.add_argument('--tag', default='[台語]'); ap.add_argument('--min-score', type=float, default=None, help='aligned rows with a score: drop those whose alignment score is lower'); a = ap.parse_args(); TAG = a.tag
    from common import RELEASE
    from jinja2 import Environment, StrictUndefined
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(Path(RELEASE) / 'tokenizer.json')); tmpl = Environment(undefined=StrictUndefined).from_string((Path(RELEASE) / 'chat_template.jinja').read_text())
    src = {}
    for p in a.rows:
        for l in open(p):
            r = json.loads(l); src[r['id']] = r
    rows = []; stat = dict(aligned=0, kept=0, no_token=0)
    for p in a.aligned:
        for l in open(p):
            al = json.loads(l); r = src[al['id']]; stat['aligned'] += 1
            if a.min_score is not None and al.get('score', 0.0) < a.min_score:
                stat['low_score'] = stat.get('low_score', 0) + 1; continue
            full = TAG + r['han']; prompt = tmpl.render(messages=[{'role': 'user', 'content': full}], add_generation_prompt=True, bos_token='<s>', eos_token='</s>')
            enc = tok.encode(prompt, add_special_tokens=False); o = prompt.rindex(full) + len(TAG); pos = [o + m.start() for m in HAN.finditer(r['han'])]; n = len(r['syl'])
            if not pos:
                stat['no_token'] += 1; continue
            d = [e - b for ph, (b, e) in zip(al['phones'], al['intervals']) if ph != '<silence>']
            tk = []
            for c in pos:
                t = next((q for q, (x, z) in enumerate(enc.offsets) if x <= c < z), None); tk.append(t)
            if any(t is None for t in tk):
                stat['no_token'] += 1; continue
            of_syl = [tk[k] if len(pos) == n else tk[min(int((k + 0.5) / n * len(pos)), len(pos) - 1)] for k in range(n)]; tokens = []; last = 1
            for ph, k in zip(al['phones'], al['syl']):
                last = of_syl[k] if k >= 0 else last; tokens.append(last)
            stat['kept'] += 1
            rows.append(dict(record_id=r['id'], text=full, phones=[ROW[x] if x != '<silence>' else x for x in al['phones']], intervals=al['intervals'], tokens=tokens, n_tokens=len(enc.ids), audio=r['audio'], samples=r['samples'],
                             speaker_id=None, split='validation' if a.val_every and stat['kept'] % a.val_every == 0 else 'train', n_en=0, stressed=True, desc=None, has_spk=True, lang='nan', syl_idx=al['syl'], tl=r['syl'], zh=r.get('zh'), src=r.get('src', '')))
    with Pool(a.jobs) as pool:
        jobs = [(i, r['audio']) for i, r in enumerate(rows)]; got = dict(x for part in pool.imap_unordered(emb, [jobs[j::a.jobs * 8] for j in range(a.jobs * 8)]) for x in part)
    for split, nm in (('train', a.name), ('validation', a.name + '_val')):
        sel = [(i, r) for i, r in enumerate(rows) if r['split'] == split and i in got]; off = [0]
        with open(D / f'{nm}.jsonl', 'wb') as f:
            for _, r in sel:
                line = (json.dumps(r, ensure_ascii=False) + '\n').encode(); f.write(line); off.append(off[-1] + len(line))
        np.save(D / f'{nm}.offsets.npy', np.array(off, np.int64)); np.save(D / f'{nm}.spk.f16.npy', np.stack([got[i] for i, _ in sel]) if sel else np.zeros((0, 192), np.float16))
        np.save(D / f'{nm}.rec.f32.npy', np.full((len(sel), 17), np.nan, np.float32)); np.save(D / f'{nm}.en.f32.npy', np.zeros(len(sel), np.float32))
        print(nm, len(sel), 'rows,', round(sum(r['samples'] for _, r in sel) / 16000 / 3600, 2), 'hours')
    acc = {}
    for r in rows:
        if r['split'] == 'train':
            for p, (s, e) in zip(r['phones'], r['intervals']):
                if p != '<silence>':
                    acc.setdefault(p, []).append(np.log(max((e - s) / 160, 1.0)))
    # the speech table sets the mean log lengths of the Taiwanese rows
    (HERE / 'data/tl_logdur.json').write_text(json.dumps(dict(mu={p: round(float(np.mean(x)), 4) for p, x in acc.items() if len(x) >= 20}, n={p: len(x) for p, x in acc.items()}, table=a.name)))      # timing_v7.stats reads it
    print(stat)
