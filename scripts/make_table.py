#!/usr/bin/env python3
"""Your recordings -> a training table of the renderer (renderer-v6/data/<name>.jsonl + side files) for Mandarin, English and
code-switched speech.  (Taiwanese: nan/mfa_nan.py + nan/phone_table.py, see docs/finetune.md.)

  1. python scripts/make_table.py prepare <rows.jsonl> <name>
        rows: {"id", "audio": 16 kHz mono 16-bit PCM wav (absolute, or relative to AF_AUDIO_ROOT), "text": the transcript as spoken,
               "desc": optional voice description, "speaker": optional speaker id}
        -> renderer-v6/data/<name>_src.jsonl (+ .offsets.npy)
  2. renderer-v6/mfa_py.sh align_cs3.py 0 100000000 <name> --table data/<name>_src --out aligned [--jobs 8]
        front-end environment, CPU: the front end reads every transcript (Mandarin phones, English phones with stress, the LM token of
        every word), the bilingual aligner of the bundle (renderer-v6/models/mfa-cs-a.zip) times the phones
        -> renderer-v6/aligned/<name>.jsonl
  3. python scripts/make_table.py build <name> [--val-every 50] [--jobs 8]
        -> renderer-v6/data/<name>.jsonl + <name>_val.jsonl with their side files: .offsets.npy, .spk.f16.npy (CAM++ embedding of the
           row's own audio), .rec.f32.npy (recording condition: unspecified), .en.f32.npy (share of English speech)
Rows the front end cannot read or the aligner rejects are dropped (step 2 prints the counts)."""
import argparse, json, os, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np, soundfile as sf
REPO = Path(__file__).resolve().parents[1]; V6 = REPO / 'renderer-v6'; D = V6 / 'data'
sys.path.insert(0, str(REPO / 'renderer-v2'))
AUDIO_ROOT = Path(os.environ.get('AF_AUDIO_ROOT', '.'))


def write_table(path, rows):
    off = [0]
    with open(str(path) + '.jsonl', 'wb') as f:
        for r in rows:
            line = (json.dumps(r, ensure_ascii=False) + '\n').encode(); f.write(line); off.append(off[-1] + len(line))
    np.save(str(path) + '.offsets.npy', np.array(off, np.int64))


def prepare(a):
    rows, bad = [], 0
    for l in open(a.rows, encoding='utf-8'):
        r = json.loads(l); p = AUDIO_ROOT / r['audio']
        try:
            info = sf.info(str(p)); ok = info.samplerate == 16000 and info.channels == 1 and info.subtype == 'PCM_16'
        except Exception:
            ok = False
        if not ok or not r.get('text', '').strip():
            bad += 1; print('skipped (needs 16 kHz mono 16-bit PCM wav and a text):', r.get('id'), file=sys.stderr); continue
        rows.append(dict(record_id=str(r['id']), text=r['text'].strip(), audio=str(p.resolve()), samples=info.frames, desc=r.get('desc'), speaker_id=r.get('speaker')))
    D.mkdir(parents=True, exist_ok=True); write_table(D / f'{a.name}_src', rows)
    print(len(rows), 'rows ->', D / f'{a.name}_src.jsonl', f'({bad} skipped)', round(sum(r['samples'] for r in rows) / 16000 / 3600, 2), 'hours')


def emb(jobs):
    import torch
    torch.set_num_threads(1)
    from spk import CamPlus
    cam = CamPlus(1); out = []
    for i, path in jobs:
        try:
            out.append((i, cam(sf.read(str(AUDIO_ROOT / path), dtype='float32')[0]).astype(np.float16)))
        except Exception as exc:
            print('speaker embedding failed', path, repr(exc)[:100], file=sys.stderr)
    return out


def build(a):
    src = {}
    for l in open(D / f'{a.name}_src.jsonl', encoding='utf-8'):
        r = json.loads(l); src[r['record_id']] = r
    rows = []
    for l in open(V6 / 'aligned' / f'{a.name}.jsonl', encoding='utf-8'):
        al = json.loads(l); s = src[al['record_id']]
        rows.append(dict(record_id=al['record_id'], text=al['text'], phones=al['phones'], intervals=al['intervals'], tokens=al['tokens'], n_tokens=al['n_tokens'],
                         audio=s['audio'], samples=s['samples'], speaker_id=s.get('speaker_id'), n_en=al['n_en'], stressed=al.get('stressed', True), desc=s.get('desc'),
                         has_spk=True, lang='cs' if al['n_en'] else 'zh'))
    with Pool(a.jobs) as pool:
        jobs = [(i, r['audio']) for i, r in enumerate(rows)]; got = dict(x for part in pool.imap_unordered(emb, [jobs[j::a.jobs * 4] for j in range(a.jobs * 4)]) for x in part)
    for k, r in enumerate(rows):
        r['split'] = 'validation' if a.val_every and k % a.val_every == a.val_every - 1 else 'train'
    for split, nm in (('train', a.name), ('validation', a.name + '_val')):
        sel = [(i, r) for i, r in enumerate(rows) if r['split'] == split and i in got]
        write_table(D / nm, [r for _, r in sel])
        np.save(D / f'{nm}.spk.f16.npy', np.stack([got[i] for i, _ in sel]) if sel else np.zeros((0, 192), np.float16))
        np.save(D / f'{nm}.rec.f32.npy', np.full((len(sel), 17), np.nan, np.float32))
        en = [sum(e - b for p, (b, e) in zip(r['phones'], r['intervals']) if p.startswith('en_')) / max(1, r['samples']) for _, r in sel]
        np.save(D / f'{nm}.en.f32.npy', np.array(en, np.float32))
        print(nm, len(sel), 'rows,', round(sum(r['samples'] for _, r in sel) / 16000 / 3600, 3), 'hours')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('prepare'); p.add_argument('rows'); p.add_argument('name')
    b = sub.add_parser('build'); b.add_argument('name'); b.add_argument('--val-every', type=int, default=50); b.add_argument('--jobs', type=int, default=8)
    a = ap.parse_args()
    prepare(a) if a.cmd == 'prepare' else build(a)
