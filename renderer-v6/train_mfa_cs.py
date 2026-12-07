#!/usr/bin/env python3
"""A bilingual forced aligner for the code-switch corpus: an MFA acoustic model trained on code-switch records with the English words
spelled in their OWN phones.  Until now (align_cs.py / align_cs2.py) every English phone was aligned through a Mandarin proxy phone with
the pinned Mandarin model, so the least reliable boundaries of the corpus are the ones at the switch points (STATUS 2026-11-16: 35-47 %
of the "silences" after English words are not silent; 2026-11-17: literature on forced alignment as the limit of naturalness).

  mfa_py.sh train_mfa_cs.py <records> [--jobs 100] [--name cs-a] [--min-en 2]     (front-end environment, CPU; scratch space in $AF_WORK, default /tmp)
     -> models/mfa-<name>.zip (acoustic model), models/mfa-<name>.json (phone table, statistics)
Records: the first rows of data/cs_index.shuf.jsonl (a uniform sample) of 3-20 s with at least --min-en English words that the front end
reads.  One directory per record (cepstral mean per utterance, as at alignment time), no speaker adaptation stages: the model is used
without adaptation (align_cs3.py).  English phone 'en_AH1' is called 'ENAH1' inside MFA (mfa_name / our_name)."""
import argparse, hashlib, json, os, re, shutil, subprocess, sys, time, wave
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
AUDIO_ROOT = Path(os.environ.get('AF_AUDIO_ROOT', '.')); LATIN = re.compile(r"[A-Za-z][A-Za-z']*")
CONFIG = """beam: 10
retry_beam: 40
training:
  - monophone:
      subset: 10000
      boost_silence: 1.25
  - triphone:
      subset: 30000
      boost_silence: 1.25
      num_leaves: 2500
      max_gaussians: 20000
  - lda:
      subset: 0
      num_leaves: 5000
      max_gaussians: 80000
"""


def mfa_name(p):
    return 'EN' + p[3:] if p.startswith('en_') else p


def our_name(p):
    return 'en_' + p[2:] if re.fullmatch(r'EN[A-Z]+1?', p) else p


def init():
    global FE
    from frontend_cs2 import CSFrontend2
    FE = CSFrontend2()


def words_of(o):
    """[(alias, [candidate pronunciations as MFA phone strings])] of a front-end result: Mandarin words keep their candidates, English words get
    every pronunciation in English phones"""
    out = []
    for w in o['words']:
        cands = sorted({' '.join(mfa_name(p) for p in a) for a in w['alts']} if w.get('lang') == 'en' else {' '.join(c) for c in w['candidates']})
        out.append(('w' + hashlib.sha256('|'.join(cands).encode()).hexdigest()[:22], cands))
    return out


def front(line):
    try:
        return FE(json.loads(line)['text'], align=True), None
    except Exception as exc:
        return None, (getattr(exc, 'reason', None) or str(exc).split(':')[0])[:40]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('records', type=int); ap.add_argument('--jobs', type=int, default=100); ap.add_argument('--name', default='cs-a')
    ap.add_argument('--min-en', type=int, default=2); ap.add_argument('--index', default='data/cs_index.shuf.jsonl'); a = ap.parse_args(); t0 = time.time()
    work = Path(os.environ.get('AF_WORK', '/tmp')) / f'af-mfa-{a.name}'; shutil.rmtree(work, ignore_errors=True); corpus = work / 'corpus'; corpus.mkdir(parents=True); lines = []
    with open(HERE / a.index) as f:
        for line in f:
            r = json.loads(line)
            if 3 <= (r['end_sample'] - r['start_sample']) / 16000 <= 20 and r['start_sample'] == 0 and len(LATIN.findall(r['text'])) >= a.min_en:
                lines.append(line)
            if len(lines) >= int(a.records * 1.25):              # some fail in the front end
                break
    with Pool(a.jobs, initializer=init) as pool:
        done = pool.map(front, lines, chunksize=16)
    stat = Counter(); aliases = {}; n_en = n_zh = 0; seconds = 0.0; ids = []
    for line, (o, err) in zip(lines, done):
        if len(ids) >= a.records:
            break
        r = json.loads(line); rid = r['record_id']
        if o is None:
            stat['frontend:' + err] += 1; continue
        path = AUDIO_ROOT / r['relative_audio_path']
        try:
            with wave.open(str(path)) as w:
                n, rate = w.getnframes(), w.getframerate()
        except Exception:
            stat['audio_unreadable'] += 1; continue
        if rate != 16000 or n != r['end_sample']:
            stat['audio_window_mismatch'] += 1; continue
        ws = words_of(o); aliases.update(ws); d = corpus / ('record-' + rid); d.mkdir(); os.symlink(path, d / (rid + '.wav')); (d / (rid + '.lab')).write_text(' '.join(x for x, _ in ws))
        n_en += sum(w.get('lang') == 'en' for w in o['words']); n_zh += sum(w.get('lang') != 'en' for w in o['words']); seconds += n / 16000; ids.append(rid)
    dp = work / 'cs.dict'; dp.write_text(''.join(f'{alias}\t{p}\n' for alias, cands in sorted(aliases.items()) for p in cands)); (work / 'train.yaml').write_text(CONFIG)
    phones = Counter(p for cands in aliases.values() for c in cands for p in c.split())
    print(json.dumps(dict(records=len(ids), hours=round(seconds / 3600, 1), english_words=n_en, mandarin_words=n_zh, word_types=len(aliases), phones=len(phones),
                          english_phones=sum(p.startswith('EN') for p in phones), prepare_seconds=round(time.time() - t0), **stat)), flush=True)
    out = HERE / 'models' / f'mfa-{a.name}.zip'
    cmd = [str(Path(sys.executable).parent / 'mfa'), 'train', str(corpus), str(dp), str(out), '--config_path', str(work / 'train.yaml'), '--no_use_postgres', '--num_jobs', str(a.jobs),
           '--clean', '--overwrite', '--output_directory', str(work / 'train-alignments'), '--output_format', 'json']
    with open(HERE / 'logs' / f'mfa-train-{a.name}.log', 'wb') as log:
        rc = subprocess.run(cmd, env=dict(os.environ, MFA_ROOT_DIR=str(work / 'mfa-state'), OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1'), stdout=log, stderr=subprocess.STDOUT).returncode
    (HERE / 'models' / f'mfa-{a.name}.json').write_text(json.dumps(dict(records=len(ids), hours=seconds / 3600, phones=dict(phones.most_common()), returncode=rc, seconds=time.time() - t0,
                                                                        first_ids=ids[:5], index=a.index, min_en=a.min_en, config=CONFIG), ensure_ascii=False, indent=1))
    print(json.dumps(dict(returncode=rc, model=str(out), exists=out.exists(), seconds=round(time.time() - t0))), flush=True)


if __name__ == '__main__':
    main()
