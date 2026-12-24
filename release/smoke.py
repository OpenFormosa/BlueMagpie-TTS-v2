#!/usr/bin/env python3
"""Every function of the release through ONE default engine (Engine() with no arguments).
  python release/smoke.py [out dir=out/smoke] [--device cpu]   -> wavs + items.json; a line per item
The cloning items use a voice the engine itself made first (no recording is shipped)."""
import json, sys, time
from pathlib import Path
import numpy as np, soundfile as sf
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'renderer-v5'))
import engine
from engine import Engine
dev = sys.argv[sys.argv.index('--device') + 1] if '--device' in sys.argv else 'cuda:0'
args = [x for j, x in enumerate(sys.argv[1:], 1) if not x.startswith('--') and sys.argv[j - 1] != '--device']
out = Path(args[0] if args else 'out/smoke'); out.mkdir(parents=True, exist_ok=True)
t0 = time.time(); eng = Engine(device=dev); print(f'loaded in {time.time() - t0:.0f} s', flush=True)
ref, info = eng.synth('大家好，這是一段用來複製聲音的參考語音，大約五秒鐘。', seed=7, no_reference='prior'); sf.write(out / 'reference.wav', ref, 16000); voice = info.get('voice')
ITEMS = [('zh', '今天我們要講的是語音合成，就是讓機器把文字唸出來。', {}),
         ('en', 'Speech synthesis turns text into natural sounding speech.', {}),
         ('cs', '這個 model 的 learning rate 要調小一點，不然 loss 會爆掉。', {}),
         ('desc', '歡迎收聽今天的節目，我們馬上開始。', dict(description='年輕女性，語氣活潑開朗，語速稍快。')),
         ('clone-ref', '大家好，這段聲音是照著一段錄音的聲音合成的。', dict(reference=str(out / 'reference.wav'))),
         ('clone-voice', '同一個聲音也可以存起來重複使用。', dict(voice=voice)),
         ('markup', '這件事[非常]{重}重要，{0.5s}請把[銀行]{yin2 hang2}的資料[再確認一次]{1.5s}。', {}),
         ('number', '這門課有 1280 位同學選修，平均分數是 87.5 分。', {}),
         ('nan', '[台語]逐家好，今仔日欲來講機器學習。', {}),
         ('nan-zh', '[台語]下雨了，出門要記得帶雨傘。', {}),
         ('nan-mix', '這家店的滷肉飯真的[好食]{台:hó-tsia̍h}，下次再來。', {}),
         ('nan-place', '[台語]阮阿母逐日去菜市仔買雞肉。', dict(description='臺北腔'))]
items = []; failed = 0
for iid, text, kw in ITEMS:
    t = time.time()
    try:
        y, info = eng.synth(text, seed=0, **kw); sf.write(out / f'{iid}.wav', np.asarray(y, np.float32), 16000, subtype='PCM_16')
        items.append(dict(id=iid, text=text, seconds=round(len(y) / 16000, 2), took=round(time.time() - t, 1), tw_text=info.get('tw_text'), place=info.get('place'),
                          pitch_breaks=[c['pitch_breaks'] for c in info['chunks']], pitch_slowed=[c['pitch_slowed'] for c in info['chunks']]))      # both repairs of the pitch ran on every chunk
        print(f"{iid:12s} {len(y) / 16000:5.1f} s  ({time.time() - t:5.1f} s)  {info.get('tw_text') or ''} {info.get('place') or ''}", flush=True)
    except Exception as exc:
        failed += 1; items.append(dict(id=iid, text=text, failed=repr(exc)[:200])); print(f'{iid:12s} FAILED {exc!r}'[:300], flush=True)
text = ITEMS[1][1]; t = time.time(); peaks = []; check = engine.pitch_breaks      # the same sentence as a stream: the check for pitch breaks has to hear every block at its true level
engine.pitch_breaks = lambda y: peaks.append(float(np.abs(y).max())) or check(y)
try:
    y = np.concatenate(list(eng.synth_stream(text, seed=0, block=20))); sf.write(out / 'stream.wav', y, 16000, subtype='PCM_16')
    if not peaks or max(peaks) > 2 * np.abs(y).max():
        raise RuntimeError(f'{len(peaks)} checks, loudest sample {max(peaks, default=0):.2f}, in the clip {np.abs(y).max():.2f}')
    items.append(dict(id='stream', text=text, seconds=round(len(y) / 16000, 2), took=round(time.time() - t, 1))); print(f"{'stream':12s} {len(y) / 16000:5.1f} s  ({time.time() - t:5.1f} s)", flush=True)
except Exception as exc:
    failed += 1; items.append(dict(id='stream', text=text, failed=repr(exc)[:200])); print(f"{'stream':12s} FAILED {exc!r}"[:300], flush=True)
(out / 'items.json').write_text(json.dumps(items, ensure_ascii=False, indent=1)); print('functions', len(items), 'failed', failed)
sys.exit(1 if failed else 0)
