#!/usr/bin/env python3
"""Re-alignment of the rows of a training table with the bilingual acoustic model of train_mfa_cs.py (English words in their own phones;
no Mandarin proxy phones).  The rows keep their place: the output is keyed by record_id and rebuild_table.py puts the new phones / intervals
into a copy of the table, so every side table (speaker embeddings, measured condition, ...) stays valid.

  mfa_py.sh align_cs3.py <first row> <rows> <part name> [--jobs 16] [--table data/cs_train_v2j] [--model models/mfa-cs-a.zip] [--out aligned3]
      -> <out>/<part>.jsonl: record_id, text, phones, intervals [[start, end] samples], tokens, n_tokens, n_en, stressed, g2p
Front end: frontend_cs2.CSFrontend2 for every row (hand lexicon / n-best of the letter-to-phone model: the aligner picks the pronunciation
per occurrence, now by English acoustics).  Conventions as align_cs2.py: one alias per word with all its candidates, `sil` -> <silence>
bound to the previous word's token, the alignment must cover the whole file, optional silence only between words.
Tones: the aligner chooses among the dictionary's pronunciations, which have no tone sandhi and some tones that Taiwan does not use.  Its
choice then goes through the same rules as at inference (Frontend.spoken_tones), so that the renderer is trained on the labels it will be given."""
import argparse, json, os, shutil, subprocess, sys, time, wave
from collections import Counter
from multiprocessing import Pool
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import train_mfa_cs  # noqa: E402
from train_mfa_cs import AUDIO_ROOT, front, init, mfa_name, words_of  # noqa: E402


def spoken(job):
    """(text, [[span, phones]]) of the Mandarin words as aligned -> the phones of each word with the tones that inference would write"""
    text, heard = job; got = {tuple(w['span']): w['phones'] for w in train_mfa_cs.FE(text, heard={tuple(s): p for s, p in heard})['words']}
    return [got[tuple(s)] for s, _ in heard]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('first', type=int); ap.add_argument('rows', type=int); ap.add_argument('part'); ap.add_argument('--jobs', type=int, default=16)
    ap.add_argument('--keep', action='store_true'); ap.add_argument('--table', default='data/cs_train_v2j'); ap.add_argument('--model', default='models/mfa-cs-a.zip'); ap.add_argument('--out', default='aligned3'); ap.add_argument('--beam', type=int, default=0, help='MFA beam (retry beam = 4 x); 0 keeps the MFA default')
    a = ap.parse_args(); t0 = time.time(); out = HERE / a.out / f'{a.part}.jsonl'
    if out.exists():
        print('exists', out); return
    work = Path(os.environ.get('AF_WORK', '/tmp')) / 'af-align' / a.part; shutil.rmtree(work, ignore_errors=True); corpus = work / 'corpus'; corpus.mkdir(parents=True); (HERE / a.out).mkdir(exist_ok=True)
    off = np.load(HERE / f'{a.table}.offsets.npy'); lines = []
    with open(HERE / f'{a.table}.jsonl', 'rb') as f:
        for k in range(a.first, min(a.first + a.rows, len(off) - 1)):
            f.seek(int(off[k])); r = json.loads(f.read(int(off[k + 1] - off[k]))); lines.append(json.dumps(dict(record_id=r['record_id'], text=r['text'], audio=r['audio'], samples=r['samples'])))
    with Pool(a.jobs, initializer=init) as pool:
        done = pool.map(front, lines, chunksize=16)
    stat = Counter(); sel = {}; aliases = {}; rows = []
    for line, (o, err) in zip(lines, done):
        r = json.loads(line); rid = r['record_id']
        if o is None:
            stat['frontend:' + err] += 1; continue
        path = AUDIO_ROOT / r['audio']
        try:
            with wave.open(str(path)) as w:
                n, rate = w.getnframes(), w.getframerate()
        except Exception:
            stat['audio_unreadable'] += 1; continue
        if rate != 16000 or n != r['samples']:
            stat['audio_window_mismatch'] += 1; continue
        ws = words_of(o); aliases.update(ws); names = [x for x, _ in ws]
        d = corpus / ('record-' + rid); d.mkdir(); os.symlink(path, d / (rid + '.wav')); (d / (rid + '.lab')).write_text(' '.join(names)); sel[rid] = (r, o, names, n)
    dp = work / 'cs.dict'; dp.write_text(''.join(f'{alias}\t{p}\n' for alias, cands in sorted(aliases.items()) for p in cands)); (work / 'alignment.yaml').write_text('uses_speaker_adaptation: false\n' + (f'beam: {a.beam}\nretry_beam: {4 * a.beam}\n' if a.beam else ''))
    cmd = [str(Path(sys.executable).parent / 'mfa'), 'align', str(corpus), str(dp), str(HERE / a.model), str(work / 'out'), '--no_tokenization', '--no_use_postgres', '--num_jobs', str(a.jobs),
           '--output_format', 'json', '--no_textgrid_cleanup', '--config_path', str(work / 'alignment.yaml'), '--clean', '--overwrite']
    with open(work / 'mfa.log', 'wb') as log:
        rc = subprocess.run(cmd, env=dict(os.environ, MFA_ROOT_DIR=str(work / 'mfa-state'), OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1'), stdout=log, stderr=subprocess.STDOUT, timeout=6 * 3600).returncode
    stat['mfa_returncode'] = rc
    for rid, (r, o, names, n) in sel.items():
        p = work / 'out' / ('record-' + rid) / (rid + '.json'); p = p if p.is_file() else work / 'out' / (rid + '.json')
        if not p.is_file():
            stat['mfa_output_missing'] += 1; continue
        raw = json.loads(p.read_text()); W = raw['tiers']['words']['entries']; P = raw['tiers']['phones']['entries']; lex = [w for w in W if w[2] != '<eps>']
        if [w[2] for w in lex] != names:
            stat['word_sequence_mismatch'] += 1; continue
        words = iter(o['words']); spans = [(round(x * 16000), round(y * 16000), lab, next(words) if lab != '<eps>' else None) for x, y, lab in W]
        phones, iv, tok = [], [], []; prev = 0; last = o['prefix_token']; ok = True; buf = {}; zh = {}
        for x, y, ph in P:
            s, e = round(x * 16000), round(y * 16000); m = [w for w in spans if w[0] <= s and e <= w[1]]
            if ph in ('spn', '<unk>') or s != prev or not s < e <= n or len(m) != 1:
                ok = False; break
            _, _, lab, w = m[0]
            if ph == 'sil':
                if lab != '<eps>':
                    ok = False; break
                phones.append('<silence>'); tok.append(last)
            else:
                if w is None:
                    ok = False; break
                if w.get('lang') == 'en':
                    b = buf.setdefault(id(w), (w, [], [])); b[1].append(ph); b[2].append(len(phones))
                else:
                    zh.setdefault(tuple(w['span']), []).append(len(phones))
                last = w['token']; phones.append(ph); tok.append(last)
            iv.append([s, e]); prev = e
        picks = []
        for w, got, where in buf.values():                       # which pronunciation of the word did the aligner take
            i = next((i for i, alt in enumerate(w['alts']) if [mfa_name(x) for x in alt] == got), None)
            if i is None:
                ok = False; break
            for k, sym in zip(where, w['alts'][i]):
                phones[k] = sym
            if w['how'] in ('g2p', 'extra', 'voted', 'split') or len(w['alts']) > 1:
                picks.append([w['word'], w['how'], i, len(w['alts'])]); stat['g2p_words'] += 1; stat['g2p_not_first'] += i > 0
        if not ok or prev != n or not phones or len(buf) != sum(w.get('lang') == 'en' for w in o['words']):
            stat['alignment_rejected'] += 1; continue
        stat['aligned'] += 1
        rows.append((dict(record_id=rid, text=r['text'], phones=phones, intervals=iv, tokens=tok, n_tokens=o['n_tokens'], n_en=sum(p.startswith('en_') for p in phones),
                          stressed=True, g2p=picks), zh))
    with Pool(a.jobs, initializer=init) as pool:
        labels = pool.map(spoken, [(row['text'], [[span, [row['phones'][k] for k in at]] for span, at in zh.items()]) for row, zh in rows], chunksize=16)
    with open(str(out) + '.tmp', 'w') as fo:
        for (row, zh), new in zip(rows, labels):
            for at, phones in zip(zh.values(), new):
                stat['tones'] += sum(any(c in '˥˦˧˨˩' for c in p) for p in phones); stat['tones_changed'] += sum(row['phones'][k] != p for k, p in zip(at, phones, strict=True))
                for k, p in zip(at, phones):
                    row['phones'][k] = p
            fo.write(json.dumps(row, ensure_ascii=False) + '\n')
    os.replace(str(out) + '.tmp', out)
    if not a.keep:
        shutil.rmtree(work, ignore_errors=True)
    print(json.dumps(dict(part=a.part, rows=a.rows, seconds=round(time.time() - t0), **stat)), flush=True)


if __name__ == '__main__':
    main()
