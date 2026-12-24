"""Queue, limits, audio and WebSocket flow of the demo server, with the model replaced by a stub (TTS_FAKE=1).

    TTS_FAKE=1 TTS_WORKERS=2 python -m uvicorn server:app --app-dir deploy/demo --port 8765 &
    TTS_DEMO_URL=http://127.0.0.1:8765 pytest deploy/demo/tests
"""
import asyncio
import base64
import io
import json
import os
import wave

import httpx
import numpy as np
import pytest

URL = os.environ.get('TTS_DEMO_URL', '')
pytestmark = pytest.mark.skipif(not URL, reason='set TTS_DEMO_URL to a running demo server with TTS_FAKE=1')
TEXT = '出門的時候記得順便把垃圾拿去丟。'


def recording(seconds=4., level=.1):
    """What the page sends for a recording: base64 of 16 kHz mono 16-bit samples."""
    t = np.arange(int(16000 * seconds)) / 16000
    x = level * np.sin(2 * np.pi * 180 * t) * (.6 + .4 * np.sin(2 * np.pi * 3 * t))
    return base64.b64encode((x * 32767).astype('<i2').tobytes()).decode()


async def submit(c, ip, **settings):
    body = {'text': TEXT, 'lang': 'zh', 'voice': 'bright', 'seed': 0, 'rate': 1.0, **settings}
    return await c.post(URL + '/api/jobs', json=body, headers={'CF-Connecting-IP': ip})


async def wait_done(c, job_id, timeout=60):
    for _ in range(timeout * 5):
        r = (await c.get(URL + f'/api/jobs/{job_id}')).json()
        if r['status'] in ('done', 'error', 'cancelled'):
            return r
        await asyncio.sleep(.2)
    raise TimeoutError(job_id)


def test_every_voice_returns_a_wav():
    async def run():
        async with httpx.AsyncClient(timeout=30) as c:
            voices = [('bright', {}), ('lively', {}), ('calm', {}), ('random', {}),
                      ('custom', {'description': '聲音溫和、說故事的語氣'})]
            for i, (voice, extra) in enumerate(voices):
                r = await submit(c, f'10.0.1.{i}', voice=voice, **extra)
                assert r.status_code == 200, r.text
                d = await wait_done(c, r.json()['id'])
                assert d['status'] == 'done' and d['duration'] > 0 and d['audio'].endswith('/audio'), d
                a = await c.get(URL + d['audio'])
                assert a.status_code == 200 and a.headers['content-type'] == 'audio/wav'
                assert a.headers['cache-control'] == 'no-store'
                w = wave.open(io.BytesIO(a.content))
                assert (w.getframerate(), w.getnchannels(), w.getsampwidth()) == (16000, 1, 2)
                assert abs(w.getnframes() / 16000 - d['duration']) < .02
    asyncio.run(run())


def test_taiwanese_shows_the_text_it_read():
    async def run():
        async with httpx.AsyncClient(timeout=30) as c:
            r = await submit(c, '10.0.2.1', lang='nan', text='逐家好，今仔日欲來講機器學習。')
            assert r.status_code == 200, r.text
            d = await wait_done(c, r.json()['id'])
            assert d['status'] == 'done' and d['tw_text'].startswith('逐家好')
    asyncio.run(run())


def test_range_request():
    async def run():
        async with httpx.AsyncClient(timeout=30) as c:
            d = await wait_done(c, (await submit(c, '10.0.3.1')).json()['id'])
            full = (await c.get(URL + d['audio'])).content
            part = await c.get(URL + d['audio'], headers={'Range': 'bytes=0-99'})
            assert part.status_code == 206 and part.content == full[:100]
            assert part.headers['content-range'] == f'bytes 0-99/{len(full)}'
            tail = await c.get(URL + d['audio'], headers={'Range': 'bytes=-10'})
            assert tail.status_code == 206 and tail.content == full[-10:]
            assert (await c.get(URL + d['audio'], headers={'Range': f'bytes={len(full)}-'})).status_code == 416
    asyncio.run(run())


def test_queue_serves_everyone_in_order():
    async def run():
        async with httpx.AsyncClient(timeout=30) as c:
            rs = [await submit(c, f'10.0.0.{i}') for i in range(6)]
            assert all(r.status_code == 200 for r in rs), [r.text for r in rs]
            first = [r.json() for r in rs]
            queued = [j['position'] for j in first if j['status'] == 'queued']
            assert queued == sorted(queued) and (not queued or queued[0] == 1)
            done = await asyncio.gather(*(wait_done(c, j['id']) for j in first))
            assert all(d['status'] == 'done' for d in done)
    asyncio.run(run())


def test_limits():
    async def run():
        async with httpx.AsyncClient(timeout=30) as c:
            a = await submit(c, '10.1.0.1', fake_delay=2)
            b = await submit(c, '10.1.0.1')                                   # same visitor, first job not finished
            assert a.status_code == 200 and b.status_code == 429
            bad = [dict(text=''), dict(text='   \n '), dict(text='好' * 201),
                   dict(text='等一下{12s}好了。'), dict(text='[好久]{11s}。'), dict(text='{@61s}開始。'),
                   dict(rate=2.0), dict(rate='abc'), dict(rate=float('nan')), dict(seed=-1), dict(seed=2 ** 31),
                   dict(voice='xx'), dict(lang='en'), dict(voice='custom'), dict(voice='custom', description='好' * 81)]
            for k, settings in enumerate(bad):
                body = {'text': TEXT, 'lang': 'zh', 'voice': 'bright', 'seed': 0, 'rate': 1.0, **settings}
                r = await c.post(URL + '/api/jobs', content=json.dumps(body, allow_nan=True),
                                 headers={'CF-Connecting-IP': f'10.1.1.{k}', 'Content-Type': 'application/json'})
                assert r.status_code == 400, (settings, r.status_code, r.text)
            ok = await submit(c, '10.1.2.1', text='停一下{10s}，[就這樣]{2.5s}，{@60s}好。')     # the caps themselves are fine
            assert ok.status_code == 200, ok.text
            for k, raw in enumerate([b'not json', b'[1, 2]', b'\xff\xfe']):
                r = await c.post(URL + '/api/jobs', content=raw, headers={'CF-Connecting-IP': f'10.1.3.{k}'})
                assert r.status_code == 400
            big = await c.post(URL + '/api/jobs', content=b'{"text": "' + b'a' * 1_000_000 + b'"}',
                               headers={'CF-Connecting-IP': '10.1.4.1', 'Content-Type': 'application/json'})
            assert big.status_code == 413
            markup = await wait_done(c, (await submit(c, '10.1.5.1', text='__markup__')).json()['id'])
            assert markup['status'] == 'error' and markup['detail'] and '標記' in markup['message']
            broken = await wait_done(c, (await submit(c, '10.1.5.2', text='__fail__')).json()['id'])
            assert broken['status'] == 'error' and 'detail' not in broken
            await wait_done(c, a.json()['id']); await wait_done(c, ok.json()['id'])
    asyncio.run(run())


def test_clone_then_keep_the_voice():
    async def run():
        async with httpx.AsyncClient(timeout=30) as c:
            r = await submit(c, '10.4.0.1', voice='clone', recording=recording(), consent=True, description='語氣溫和')
            assert r.status_code == 200, r.text
            d = await wait_done(c, r.json()['id'])
            assert d['status'] == 'done', d
            v = np.frombuffer(base64.b64decode(d['voice_data']), '<f4')
            assert v.shape == (192,) and abs(float(np.linalg.norm(v)) - 1) < 1e-3
            r = await submit(c, '10.4.0.1', voice='saved', embedding=d['voice_data'], consent=True, seed=5)
            again = await wait_done(c, r.json()['id'])
            assert again['status'] == 'done' and again['voice_data'] == d['voice_data']
            longest = await submit(c, '10.4.0.2', voice='clone', recording=recording(15), consent=True)
            assert longest.status_code == 200, longest.text
            await wait_done(c, longest.json()['id'])
    asyncio.run(run())


def test_clone_refusals():
    async def run():
        async with httpx.AsyncClient(timeout=30) as c:
            ok, voice = recording(), base64.b64encode(np.ones(192, '<f4').tobytes()).decode()
            bad = [(dict(voice='clone', recording=ok), '同意'), (dict(voice='clone', recording=ok, consent='yes'), '同意'),
                   (dict(voice='clone', consent=True), '錄'), (dict(voice='clone', consent=True, recording='***'), '讀不懂'),
                   (dict(voice='clone', consent=True, recording=recording(1.5)), '太短'),
                   (dict(voice='clone', consent=True, recording=recording(15.5)), '讀不懂'),
                   (dict(voice='clone', consent=True, recording=recording(level=.0005)), '沒有聲音'),
                   (dict(voice='saved', embedding=voice), '同意'), (dict(voice='saved', consent=True), '聲音檔'),
                   (dict(voice='saved', consent=True, embedding=voice[:100]), '聲音檔'),
                   (dict(voice='saved', consent=True,
                         embedding=base64.b64encode(np.full(192, np.nan, '<f4').tobytes()).decode()), '聲音檔')]
            for k, (settings, word) in enumerate(bad):
                r = await submit(c, f'10.4.1.{k}', **settings)
                assert r.status_code == 400 and word in r.json()['detail'], (k, r.status_code, r.text)
    asyncio.run(run())


def test_every_option_is_accepted_and_checked():
    async def run():
        async with httpx.AsyncClient(timeout=30) as c:
            good = [dict(duration=3), dict(text='{@0.0-2.0s}第一句。{@2.5-4.0s}第二句。', fit='max'), dict(steps=4), dict(cfg=1.5),
                    dict(tau=1, pi=-1), dict(repair=False), dict(pauses='punct'), dict(lang='nan', text='逐家好。', place='臺北'),
                    dict(text='[' + '好' * 200 + ']{x1.1}')]
            jobs = [await submit(c, f'10.5.0.{k}', fake_delay=0, **g) for k, g in enumerate(good)]
            assert all(r.status_code == 200 for r in jobs), [r.text for r in jobs]
            done = [await wait_done(c, r.json()['id']) for r in jobs]
            assert all(d['status'] == 'done' for d in done)
            assert done[0]['duration'] == 3 and done[7]['place'] == '臺北'
            bad = [dict(duration=61), dict(duration=.1), dict(fit='x'), dict(steps=3), dict(steps=40), dict(cfg=9), dict(tau=3),
                   dict(steps=True), dict(place='月球'), dict(text='{9s}' * 7 + '好'), dict(text='[好]{11s 重}'), dict(text='好{0.1s}' * 90),
                   dict(text='[]{重}{1s}')]
            for k, settings in enumerate(bad):
                r = await submit(c, f'10.5.1.{k}', **settings)
                assert r.status_code == 400, (settings, r.status_code, r.text)
    asyncio.run(run())


def test_stream_sends_the_audio_while_it_is_made():
    import websockets

    async def follow(job_id):
        pcm, states, first_at_running = b'', [], False
        async with websockets.connect(URL.replace('http', 'ws') + f'/api/jobs/{job_id}/ws') as ws:
            while not states or states[-1]['status'] not in ('done', 'error'):
                m = await ws.recv()
                if isinstance(m, bytes):
                    assert not states or states[-1]['status'] != 'done'
                    pcm += m; first_at_running = True
                elif json.loads(m)['type'] == 'status':
                    states.append(json.loads(m))
        return pcm, states[-1], first_at_running

    async def run():
        async with httpx.AsyncClient(timeout=30) as c:
            r = await submit(c, '10.6.0.1', stream=True, voice='clone', recording=recording(), consent=True, fake_delay=1)
            pcm, last, live = await follow(r.json()['id'])
            assert last['status'] == 'done' and live and last['voice_data'] and 0 <= last['first_audio'] <= last['seconds']
            w = wave.open(io.BytesIO((await c.get(URL + last['audio'])).content))
            assert w.readframes(w.getnframes()) == pcm                              # the stream is the same audio as the file
            late, _, _ = await follow(r.json()['id'])                               # opened after the end: still all of it
            assert late == pcm
            r = await submit(c, '10.6.0.2', stream=True, text='__break__' + TEXT, fake_delay=1)
            pcm, last, _ = await follow(r.json()['id'])
            assert last['status'] == 'error' and len(pcm) in (0, 640 * 20)              # what was made before it failed, at most
    asyncio.run(run())


def test_websocket_pushes_status_and_cancel_frees_the_place():
    import websockets

    async def run():
        async with httpx.AsyncClient(timeout=30) as c:
            jobs = [(await submit(c, f'10.2.0.{i}', fake_delay=1.5)).json() for i in range(4)]
            last = jobs[-1]
            async with websockets.connect(URL.replace('http', 'ws') + f'/api/jobs/{last["id"]}/ws') as ws:
                m = json.loads(await ws.recv())
                assert m['type'] == 'status' and m['status'] == 'queued' and m['position'] >= 1
                await ws.send('cancel')
                while m.get('status') != 'cancelled':
                    m = json.loads(await ws.recv())
            for j in jobs[:-1]:
                await wait_done(c, j['id'])
    asyncio.run(run())


def test_page_config_and_unknown_jobs():
    async def run():
        async with httpx.AsyncClient(timeout=30) as c:
            page = await c.get(URL + '/')
            assert page.status_code == 200 and 'BlueMagpie-TTS V2' in page.text
            cfg = (await c.get(URL + '/api/config')).json()
            assert [v['id'] for v in cfg['voices']] == ['bright', 'lively', 'calm'] and cfg['maxChars'] > 0
            assert cfg['maxRef'] >= 10 and '臺北' in cfg['places'] and page.headers['permissions-policy'].count('microphone=(self)')
            assert (await c.get(URL + '/healthz')).status_code == 200
            assert 'bluemagpie_tts_demo_jobs_done_total' in (await c.get(URL + '/metrics')).text
            assert (await c.get(URL + '/api/jobs/nope')).status_code == 404
            assert (await c.get(URL + '/api/jobs/nope/audio')).status_code == 404
    asyncio.run(run())


@pytest.mark.parametrize('stream', [False, True])
def test_zz_audio_without_watermark_is_never_served(stream):
    """Runs last: the stub process that answered without the watermark stops, and the server starts a new one."""
    async def run():
        async with httpx.AsyncClient(timeout=30) as c:
            workers = (await c.get(URL + '/api/status')).json()['workers']
            d = await wait_done(c, (await submit(c, '10.3.0.1', text='__nowm__ 測試', stream=stream)).json()['id'])
            assert d['status'] == 'error' and '浮水印' in d['message'] and 'audio' not in d
            for _ in range(120):
                if (await c.get(URL + '/api/status')).json()['ready'] == workers:
                    break
                await asyncio.sleep(.5)
            again = await wait_done(c, (await submit(c, '10.3.0.2')).json()['id'])
            assert again['status'] == 'done'
    asyncio.run(run())
