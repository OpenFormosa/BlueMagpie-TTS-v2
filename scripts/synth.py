#!/usr/bin/env python3
"""Command-line synthesis with the default engine (the release bundle).

  python scripts/synth.py "今天天氣很好，我們去公園散步。" -o out.wav
  python scripts/synth.py "[台語]逐家好，今仔日欲來講機器學習。" -o tw.wav
  python scripts/synth.py "Speech synthesis turns text into speech." --reference ref.wav -o clone.wav
  python scripts/synth.py "歡迎收聽今天的節目。" --description "年輕女性，語氣活潑開朗，語速稍快。" --save-voice host.npy -o a.wav
  python scripts/synth.py "同一個聲音再說一句。" --voice host.npy -o b.wav
  python scripts/synth.py -f lines.txt -O outdir/        # one utterance per line -> outdir/0000.wav ...
  python scripts/synth.py "這段話要剛好三秒。" --duration 3.0 --device cpu -o fixed.wav

Output: 16 kHz mono 16-bit WAV.  See docs/inference.md for every option and docs/markup.md for the inline markup."""
import argparse, json, sys, time
from pathlib import Path
import numpy as np, soundfile as sf
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'renderer-v5'))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('text', nargs='?', help='text with optional markup and tags ([台語])')
    ap.add_argument('-f', '--file', help='a text file, one utterance per line'); ap.add_argument('-o', '--out', default='out.wav'); ap.add_argument('-O', '--outdir', default='out')
    ap.add_argument('--reference', help='3-10 s of clean speech of the voice to clone'); ap.add_argument('--description', help='voice / style described in words (system prompt of the LM)')
    ap.add_argument('--voice', help='.npy speaker embedding saved with --save-voice'); ap.add_argument('--save-voice', help='write the speaker embedding used to this .npy file')
    ap.add_argument('--no-reference', default='anchor', choices=['anchor', 'prior', 'none'], help='voice without reference / saved voice (docs/inference.md)')
    ap.add_argument('--seed', type=int, default=0); ap.add_argument('--steps', type=int, default=None, help='Euler steps (default: 8, or the setting of a small bundle)'); ap.add_argument('--cfg', default=None, help='guidance: a number, linear:START:END or interval:SCALE:LO:HI (default: the engine default)')
    ap.add_argument('--rate', type=float, default=1.0, help='> 1 faster'); ap.add_argument('--duration', type=float, help='exact length of the whole output in seconds')
    ap.add_argument('--tail-guidance', default=None, help='SCALE:SECONDS, guidance on the last SECONDS of speech before each pause and at the end (default: the engine default, 1.0:0.2); off = cfg everywhere')
    ap.add_argument('--en-stress', choices=('timing', 'both'), default=None, help="where the stress of English words goes: timing = the timing model only (default), both = timing model and renderer (before 2026-12-20)")
    ap.add_argument('--pauses', choices=('model', 'punct'), default=None, help="pauses inside a text: model = the plan of the timing model (default), punct = at punctuation marks only (default of a small bundle with 0 blocks)")
    ap.add_argument('--end-pause', default=None, help='SECONDS, the least silence after the last word of each chunk (default: the engine default, 0.3); off = the planned end')
    ap.add_argument('--pitch-retries', type=int, default=None, help='how often the noise around a pitch break (a voice crack) is drawn again (default: the engine default, 3); 0 = not checked')
    ap.add_argument('--pitch-speed', type=float, default=None, help='turn jumps of the pitch inside a vowel into glides of at most this many semitones per second (default: the engine default, 100); 0 = left as rendered')
    ap.add_argument('--device', default='cuda:0'); ap.add_argument('--stream', action='store_true', help='use the streaming generator (prints the time to first audio)')
    ap.add_argument('--flow-dtype', default='float32', choices=['float32', 'float16', 'bfloat16'], help='precision of the flow (float16: faster on a GPU, docs/inference.md)')
    ap.add_argument('--mlx', action='store_true', help='Apple silicon: run the flow and the text encoder with MLX (use with --device mps; docs/inference.md)')
    a = ap.parse_args()
    if not a.text and not a.file:
        ap.error('give a text or --file')
    import torch
    import engine as E
    from engine import Engine
    cfg = E.CFG if a.cfg is None else E.parse_guidance(a.cfg)
    opt = dict(flow_dtype=getattr(torch, a.flow_dtype), mlx=a.mlx)
    if a.tail_guidance is not None:
        opt['tail_guidance'] = E.parse_tail(a.tail_guidance)
    if a.en_stress is not None:
        opt['en_stress'] = a.en_stress
    if a.pauses is not None:
        opt['pauses'] = a.pauses
    if a.pitch_retries is not None:
        opt['pitch_retries'] = a.pitch_retries
    if a.pitch_speed is not None:
        opt['pitch_speed'] = a.pitch_speed
    if a.end_pause is not None:
        opt['end_pause'] = None if a.end_pause.strip().lower() in ('off', 'none') else float(a.end_pause)
    t0 = time.time(); eng = Engine(device=a.device, **opt); print(f'engine loaded in {time.time() - t0:.0f} s', file=sys.stderr)
    voice = np.load(a.voice) if a.voice else None
    jobs = [(a.text, Path(a.out))] if a.text else [(l.strip(), Path(a.outdir) / f'{k:04d}.wav') for k, l in enumerate(open(a.file, encoding='utf-8')) if l.strip()]
    for text, out in jobs:
        out.parent.mkdir(parents=True, exist_ok=True); t = time.time()
        kw = dict(description=a.description, reference=a.reference, seed=a.seed, steps=a.steps, cfg=cfg, rate=a.rate, no_reference=a.no_reference, voice=voice, duration=a.duration)
        if a.stream:
            blocks = []
            for b in eng.synth_stream(text, **dict(kw, no_reference='prior' if kw['no_reference'] == 'anchor' else kw['no_reference'])):
                if not blocks:
                    print(f'first audio after {time.time() - t:.2f} s', file=sys.stderr)
                blocks.append(b)
            y, info = np.concatenate(blocks), {}
        else:
            y, info = eng.synth(text, **kw)
        sf.write(out, np.asarray(y, np.float32), 16000, subtype='PCM_16')
        if a.save_voice and info.get('voice') is not None:
            np.save(a.save_voice, info['voice'])
        extra = {k: info[k] for k in ('tw_text', 'voice_source') if info.get(k)}
        print(f'{out}  {len(y) / 16000:.2f} s audio in {time.time() - t:.1f} s  {json.dumps(extra, ensure_ascii=False) if extra else ""}')


if __name__ == '__main__':
    main()
