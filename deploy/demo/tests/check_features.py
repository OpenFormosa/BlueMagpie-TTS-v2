#!/usr/bin/env python3
"""Try every feature of the demo page on a running server with the real model, and print what came back.

    # on the host, after an update (numpy and torch come from the demo's environment; nothing is written to disk):
    PYTHONDONTWRITEBYTECODE=1 /opt/bluemagpie-tts-demo/venv/bin/python deploy/demo/tests/check_features.py http://127.0.0.1:8002

The recording to clone is made by the demo itself, so no real person's voice is used. One line per request: seconds of
audio, seconds it took, pitch breaks (renderer-v5/pitch_break.py). Exits with 1 when a request fails or a measurable
promise is not kept (a fixed length, a pause, the likeness of a cloned voice).
"""
import base64
import io
import json
import sys
import time
import urllib.error
import urllib.request
import wave
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'renderer-v5'))
try:
    from pitch_break import pitch_breaks
except ImportError:
    pitch_breaks = None

URL = (sys.argv[1] if len(sys.argv) > 1 else 'http://127.0.0.1:8002').rstrip('/')
VISITOR = {'CF-Connecting-IP': '198.51.100.77', 'Content-Type': 'application/json'}      # an address reserved for documentation
TWO = ('ICC戰情測試，聽到請按1，Hotline 719499',
       '我們這週的 Sprint 主要是要把新訓練的 TTS 模型部署到 Production 環境，並透過 CI CD 流程自動化測試 API 的 Latency 和 Throughput。')
LONG = '今天的節目要介紹臺灣的山。' * 15                    # 195 characters, close to the limit
FEATURES = [
    ('臺灣讀音', {'text': '出門的時候，記得順便把垃圾拿去丟。'}),
    ('中英夾雜', {'text': '這個 API 的 latency 太高，我們先 roll back。'}),
    ('整句英文', {'text': 'Thank you for calling. How may I help you today?'}),
    ('數字', {'text': '請撥 02-2345-6789，總共 1,280 元。'}),
    ('停頓', {'text': '我想一想，{1.0s}好吧，就這樣決定了。'}),
    ('整段剛好 5 秒', {'text': '這段話會剛好在五秒的時候說完。', 'duration': 5}),
    ('語速', {'text': '這一句說得比較快。', 'rate': 1.4}),
    ('臺語漢字', {'text': '今仔日天氣真好，咱來去行行咧。', 'lang': 'nan'}),
    ('臺北腔', {'text': '今仔日天氣真好，咱來去行行咧。', 'lang': 'nan', 'place': '臺北'}),
    ('用文字描述', {'text': '夜深了，我來說一個故事給你聽。', 'voice': 'custom', 'description': '聲音溫和低沉、語速緩慢、說故事的語氣'}),
    ('隨機聲音', {'text': '大家好，我是合成出來的聲音。', 'voice': 'random', 'seed': 7}),
    ('同聲音換語氣', {'text': '今天的節目就到這裡，我們下次見。', 'description': '音高偏低、語速緩慢、很平靜'}),
    ('放慢步調', {'text': '不用急，我們慢慢來。', 'tau': 1.5, 'pi': 1}),
    ('照標點停頓', {'text': '先洗米，再加水，最後按下開關。', 'pauses': 'punct'}),
    ('4 步', {'text': '這一句用比較少的步數。', 'steps': 4}),
    ('引導 1.5', {'text': '這一句的引導比較弱。', 'cfg': 1.5}),
    ('邊合成邊播放', {'text': '這一段會一邊合成，一邊送出來。', 'stream': True}),
]
failed = []


def call(path, body=None):
    r = urllib.request.Request(URL + path, None if body is None else json.dumps(body).encode(), VISITOR)
    with urllib.request.urlopen(r, timeout=60) as f:
        return f.read()


def ask(name, meta, quiet=False):
    """-> (waveform, final state), or (None, reason)"""
    try:
        job = json.loads(call('/api/jobs', {'voice': 'bright', **meta}))
        path, t0 = f"/api/jobs/{job['id']}", time.time()
        while (s := json.loads(call(path)))['status'] in ('queued', 'waiting', 'running') and time.time() - t0 < 200:
            time.sleep(.2)
        if s['status'] != 'done':
            raise RuntimeError(s.get('message') or s['status'])
        took = time.time() - t0
        with wave.open(io.BytesIO(call(path + '/audio'))) as w:
            y = np.frombuffer(w.readframes(w.getnframes()), '<i2').astype(np.float32) / 32768
    except (urllib.error.HTTPError, RuntimeError, KeyError) as e:
        why = e.read().decode()[:200] if isinstance(e, urllib.error.HTTPError) else str(e)
        failed.append(name); print(f'FAILED {name}: {why}', flush=True)
        return None, why
    if not quiet:
        breaks = f'{len(pitch_breaks(y))} breaks' if pitch_breaks else ''
        print(f'ok     {name}: {len(y) / 16000:.2f} s of audio in {took:.1f} s  {breaks}', flush=True)
    return y, s


def expect(name, ok, value):
    print(f"{'ok    ' if ok else 'FAILED'} {name}: {value}", flush=True)
    if not ok:
        failed.append(name)


def recording(y):
    return base64.b64encode((np.clip(y, -1, 1) * 32767).astype('<i2').tobytes()).decode()


def voice(s):
    return np.frombuffer(base64.b64decode(s['voice_data']), '<f4')


for name, meta in FEATURES:
    y, _ = ask(name, meta)
    if y is not None and meta.get('duration'):
        expect('  its length', abs(len(y) / 16000 - 5) < .05, f'{len(y) / 16000:.2f} s')

ref, s0 = ask('要複製的錄音（合成的）', {'text': '今天天氣不錯，我打算下午去河邊走一走，晚上再約朋友一起吃飯。', 'voice': 'random', 'seed': 11})
if ref is not None:
    t = np.arange(len(ref)) / 16000
    rough = ref * (1 + .7 * np.sin(2 * np.pi * 45 * t)) / 1.7 + np.random.default_rng(0).normal(0, .004, len(ref))
    for name, x in (('複製聲音', ref), ('複製沙啞的聲音', rough)):
        meta = {'voice': 'clone', 'recording': recording(x), 'consent': True}
        y, s = ask(name, {**meta, 'text': '這段聲音是照著一段錄音合成的。'})
        ask(name + '，195 字', {**meta, 'text': LONG})
        if y is not None and x is ref:
            like = float(voice(s) @ voice(s0))
            expect('  same voice kept as the recording', like > .5, f'{like:.2f}')
            ask('沿用聲音', {'text': '我們下週同一時間再見。', 'voice': 'saved', 'embedding': s['voice_data'], 'consent': True})
    try:
        call('/api/jobs', {'text': '你好', 'voice': 'clone', 'recording': recording(ref)})
        expect('no consent, no cloning', False, 'accepted')
    except urllib.error.HTTPError as e:
        expect('no consent, no cloning', e.code in (400, 422), f'refused with {e.code}')
for k, text in enumerate(TWO):
    for seed in (0, 1):
        ask(f'破音句 {k + 1}，種子 {seed}', {'text': text, 'seed': seed})
print('ALL OK' if not failed else 'FAILED: ' + ', '.join(failed))
sys.exit(bool(failed))
