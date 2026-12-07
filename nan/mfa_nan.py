#!/usr/bin/env python3
"""Taiwanese phones in time: an MFA acoustic model trained (flat start) on recordings with Tâi-lô, and the alignment of rows with it.
A syllable = one MFA word, its phones = tl_phones.phones_of (no tones); the output carries the renderer's symbols (tl_phones.symbols_of).
  renderer-v6/mfa_py.sh ../nan/mfa_nan.py train <rows.jsonl> [--jobs 150] [--name nan-a] [--every 1] [--beam 10]
        -> renderer-v6/models/mfa-<name>.zip
  renderer-v6/mfa_py.sh ../nan/mfa_nan.py align <rows.jsonl> <first> <rows> <out.jsonl> [--jobs 60] [--name nan-a] [--beam 10]
        -> {id, phones: [symbol | '<silence>'], intervals: [[first sample, end sample]], syl: [syllable index of every phone, -1 for a silence]}
rows.jsonl: {id, audio (16 kHz wav), samples, syl: [syllables with tone digits]} (nan/gold_prep.py, ...)."""
import argparse, json, os, shutil, subprocess, sys, time
from collections import Counter
from pathlib import Path
HERE = Path(__file__).resolve().parent; G = HERE.parent; V6 = G / 'renderer-v6'; sys.path.insert(0, str(HERE))
from tl_phones import phones_of, symbols_of  # noqa: E402
CONFIG = """beam: BEAM
retry_beam: RETRY
training:
  - monophone:
      subset: 10000
      boost_silence: 1.25
  - triphone:
      subset: 20000
      boost_silence: 1.25
      num_leaves: 2000
      max_gaussians: 15000
  - lda:
      subset: 0
      num_leaves: 3000
      max_gaussians: 40000
"""


def corpus_of(rows, work):
    corpus = work / 'corpus'; corpus.mkdir(parents=True); words = {}; kept = []; stat = Counter()
    for r in rows:
        ph = [phones_of(s) for s in r['syl']]
        if not ph or any(p is None for p in ph):
            stat['odd_syllable'] += 1; continue
        names = ['x' + s.rstrip('0123456789') for s in r['syl']]; words.update({n: ' '.join(p) for n, p in zip(names, ph)})
        d = corpus / ('r-' + r['id']); d.mkdir(); os.symlink(os.path.abspath(r['audio']), d / (r['id'] + '.wav')); (d / (r['id'] + '.lab')).write_text(' '.join(names)); kept.append((r, names))
    dp = work / 'nan.dict'; dp.write_text(''.join(f'{n}\t{p}\n' for n, p in sorted(words.items()))); return corpus, dp, kept, stat


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('cmd'); ap.add_argument('rows'); ap.add_argument('first', nargs='?', type=int); ap.add_argument('n', nargs='?', type=int); ap.add_argument('out', nargs='?')
    ap.add_argument('--jobs', type=int, default=150); ap.add_argument('--name', default='nan-a'); ap.add_argument('--beam', type=int, default=10); ap.add_argument('--every', type=int, default=1); ap.add_argument('--sil-prob', type=float, default=-1.0, help='align: silence_probability of the lexicon (MFA default 0.5)'); ap.add_argument('--tag', default='nan'); a = ap.parse_args(); t0 = time.time()
    rows = [json.loads(l) for l in open(a.rows)]; mfa = str(Path(sys.executable).parent / 'mfa'); env = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
    if a.cmd == 'train':
        work = Path(os.environ.get('AF_WORK', '/tmp')) / f'af-mfa-{a.name}'; shutil.rmtree(work, ignore_errors=True); corpus, dp, kept, stat = corpus_of(rows[::a.every], work); (work / 'train.yaml').write_text(CONFIG.replace('BEAM', str(a.beam)).replace('RETRY', str(4 * a.beam)))
        print(json.dumps(dict(rows=len(kept), hours=round(sum(r['samples'] for r, _ in kept) / 16000 / 3600, 1), syllable_types=len(dp.read_text().splitlines()), **stat)), flush=True); out = V6 / 'models' / f'mfa-{a.name}.zip'
        cmd = [mfa, 'train', str(corpus), str(dp), str(out), '--config_path', str(work / 'train.yaml'), '--no_use_postgres', '--num_jobs', str(a.jobs), '--no_tokenization', '--clean', '--overwrite']
        with open(V6 / 'logs' / f'mfa-train-{a.name}.log', 'wb') as log:
            rc = subprocess.run(cmd, env=dict(env, MFA_ROOT_DIR=str(work / 'mfa-state')), stdout=log, stderr=subprocess.STDOUT).returncode
        print(json.dumps(dict(returncode=rc, model=str(out), exists=out.exists(), seconds=round(time.time() - t0))), flush=True); return
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        print('exists', out); return
    work = Path(os.environ.get('AF_WORK', '/tmp')) / f'af-align-{a.tag}' / out.stem; shutil.rmtree(work, ignore_errors=True); corpus, dp, kept, stat = corpus_of(rows[a.first:a.first + a.n], work)
    (work / 'alignment.yaml').write_text(f'uses_speaker_adaptation: false\nbeam: {a.beam}\nretry_beam: {4 * a.beam}\n' + (f'silence_probability: {a.sil_prob}\ninitial_silence_probability: 0.5\n' if a.sil_prob >= 0 else ''))
    cmd = [mfa, 'align', str(corpus), str(dp), str(V6 / 'models' / f'mfa-{a.name}.zip'), str(work / 'out'), '--no_tokenization', '--no_use_postgres', '--num_jobs', str(a.jobs), '--output_format', 'json', '--no_textgrid_cleanup',
           '--config_path', str(work / 'alignment.yaml'), '--clean', '--overwrite']
    with open(work / 'mfa.log', 'wb') as log:
        stat['mfa_returncode'] = subprocess.run(cmd, env=dict(env, MFA_ROOT_DIR=str(work / 'mfa-state')), stdout=log, stderr=subprocess.STDOUT, timeout=6 * 3600).returncode
    with open(str(out) + '.tmp', 'w') as fo:
        for r, names in kept:
            p = work / 'out' / ('r-' + r['id']) / (r['id'] + '.json'); p = p if p.is_file() else work / 'out' / (r['id'] + '.json')
            if not p.is_file():
                stat['mfa_output_missing'] += 1; continue
            raw = json.loads(p.read_text()); W = raw['tiers']['words']['entries']; P = [(round(x * 16000), round(y * 16000), ph) for x, y, ph in raw['tiers']['phones']['entries']]
            if [w[2] for w in W if w[2] != '<eps>'] != names:
                stat['word_sequence_mismatch'] += 1; continue
            phones, iv, sy = [], [], []; k = -1; ok = True; n = r['samples']; prev = 0
            for x, y, lab in W:
                s, e = round(x * 16000), round(y * 16000)
                if s != prev or not s < e <= n:
                    ok = False; break
                prev = e
                if lab == '<eps>':
                    phones.append('<silence>'); iv.append([s, e]); sy.append(-1); continue
                k += 1; sym = symbols_of(r['syl'][k]); inner = [q for q in P if s <= q[0] and q[1] <= e]
                if len(inner) != len(sym) or inner[0][0] != s or inner[-1][1] != e or [q[2] for q in inner] != phones_of(r['syl'][k]):
                    ok = False; break
                for q, name in zip(inner, sym):
                    phones.append(name); iv.append([q[0], q[1]]); sy.append(k)
            if not ok or prev != n or k != len(r['syl']) - 1:
                stat['alignment_rejected'] += 1; continue
            stat['aligned'] += 1; fo.write(json.dumps(dict(id=r['id'], phones=phones, intervals=iv, syl=sy), ensure_ascii=False) + '\n')
    os.replace(str(out) + '.tmp', out); shutil.copy(work / 'mfa.log', str(out) + '.mfa.log'); shutil.rmtree(work, ignore_errors=True); print(json.dumps(dict(out=out.name, rows=a.n, seconds=round(time.time() - t0), **stat)), flush=True)


if __name__ == '__main__':
    main()
