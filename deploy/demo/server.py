"""BlueMagpie-TTS V2 public demo server.

One host, many visitors. The server keeps a fair queue in memory, feeds it to model processes, and pushes queue
position and results to each browser over a WebSocket. Same design as the BlackBear-ASR and SikaDeer-OCR demos.

    uvicorn server:app --app-dir deploy/demo --host 127.0.0.1 --port 8002

It listens on 127.0.0.1 only. Visitors reach it through a Cloudflare Tunnel (see deploy/demo/README.md), so
Cloudflare's WAF, rate limiting and Turnstile sit in front of it.

Every setting is an environment variable (see deploy/demo/demo.env.example). TTS_FAKE=1 swaps the model for a stub
so the queue, limits and web page can be tested on any machine.

Visitors type text and pick a voice: a preset, a random one, one made from a written description, or a clone of a short
recording, for which they must confirm that the speaker agreed. What a request may contain, and how it becomes a call of
the engine, is in synthesis.py, which the Hugging Face Space (deploy/space) uses too.
Text, recordings and audio are never written to disk: the request is read into memory, a recording is dropped as soon as
its job ends, and the audio is kept in memory for 10 minutes so the visitor can play and download it, then dropped.
tests/no_disk_writes.py checks this.
Every waveform is watermarked inside the engine. A model process whose output lacks the watermark is stopped and
nothing is served from it (fail closed).
"""
from __future__ import annotations

import os
import sys

# After start-up the server must not write anything to disk (tests/no_disk_writes.py checks it).
sys.dont_write_bytecode = True
os.environ.setdefault('HF_HUB_DISABLE_TELEMETRY', '1')
os.environ.setdefault('HF_HUB_OFFLINE', '1')            # all weights are on disk before start; never download at run time
os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')
os.environ.pop('ZH2TW_URL', None)                       # the engine would send Taiwanese sentences to that server

import logging

# Visitor IP addresses stay in memory, for the rate limits only; uvicorn would otherwise log them.
logging.getLogger('uvicorn.access').disabled = True
logging.getLogger('uvicorn.error').setLevel(logging.WARNING)

import asyncio
import contextlib
import json
import math
import multiprocessing as mp
import queue
import re
import secrets
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from starlette.requests import ClientDisconnect

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from synthesis import MESSAGES, SR, Limits, Reject, classify, parse_request, prepare, public_config, run, scrub, wav

# Compiled GPU kernels would be cached as files; keep them in memory (see the BlackBear-ASR demo README).
os.environ.setdefault('CUDA_CACHE_DISABLE', '1')
os.environ.setdefault('USE_PYTORCH_KERNEL_CACHE', '0')


def _triton_cache_dir() -> None:
    """Put Triton's compiled kernels in /dev/shm (memory) when it allows running code from there.

    Some hosts mount /dev/shm noexec; Triton then keeps its default cache (~/.triton). It holds compiled GPU code only,
    never text or audio, and the warm-up in each model process compiles the kernels before the first visitor arrives.
    """
    if 'TRITON_CACHE_DIR' in os.environ:
        return
    try:
        noexec = bool(os.statvfs('/dev/shm').f_flag & os.ST_NOEXEC)
    except (OSError, AttributeError):
        noexec = True
    if not noexec:
        os.environ['TRITON_CACHE_DIR'] = '/dev/shm/bluemagpie-tts-triton'


_triton_cache_dir()


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default).strip()


@dataclass
class Settings:
    code: str = _env('TTS_CODE', str(HERE.parents[1]))         # the BlueMagpie-TTS-v2 source tree (renderer-v5/engine.py)
    device: str = _env('TTS_DEVICE', 'cuda:0')                  # cuda:N | cpu ('cuda' means cuda:0)
    threads: int = int(_env('TTS_THREADS', '10'))              # CPU threads per model process when device is cpu
    gpu_mem_gb: float = float(_env('TTS_GPU_MEM_GB', '6'))      # most GPU memory one model process may take (0 = no cap)
    workers: int = int(_env('TTS_WORKERS', '1'))               # model processes (about 5.3 GB of GPU memory each)
    max_chars: int = int(_env('TTS_MAX_CHARS', '200'))         # most spoken characters (markup not counted)
    max_raw: int = int(_env('TTS_MAX_RAW', '600'))             # longest text, markup included
    max_desc: int = int(_env('TTS_MAX_DESC', '80'))            # longest voice description
    max_ref: float = float(_env('TTS_MAX_REF', '15'))          # longest recording to clone a voice from, in seconds
    queue_max: int = int(_env('TTS_QUEUE_MAX', '30'))
    ip_active: int = int(_env('TTS_IP_ACTIVE', '1'))
    ip_per_hour: int = int(_env('TTS_IP_PER_HOUR', '60'))
    turnstile_secret: str = _env('TTS_TURNSTILE_SECRET', '')
    turnstile_sitekey: str = _env('TTS_TURNSTILE_SITEKEY', '')
    allowed_origins: list[str] = field(default_factory=lambda: [o for o in _env(
        'TTS_ALLOWED_ORIGINS', 'https://tts.openformosa.com,https://openformosa.com').split(',') if o])
    trust_cf: bool = _env('TTS_TRUST_CF', '1') == '1'
    ga_id: str = _env('TTS_GA_ID', '')
    result_ttl: float = 600.
    audio_cache_mb: float = float(_env('TTS_AUDIO_CACHE_MB', '300'))   # finished audio kept in memory, all visitors together
    fake: bool = _env('TTS_FAKE', '0') == '1'
    job_timeout: float = float(_env('TTS_JOB_TIMEOUT', '180'))

    def limits(self) -> Limits:
        return Limits(self.max_chars, self.max_raw, self.max_desc, self.max_ref)


S = Settings()
WAV_HEADER = len(wav(b''))               # bytes before the first sample in a finished WAV


# ---------------------------------------------------------------------------------------------- model processes
def _die_with_parent() -> None:
    try:
        import ctypes
        import signal
        ctypes.CDLL(None, use_errno=True).prctl(1, int(signal.SIGKILL))       # PR_SET_PDEATHSIG
        if os.getppid() == 1:
            os._exit(0)
    except Exception:
        pass


def load_engine(cfg: dict):
    """The engine and the preset voices. Raises if the engine is not usable (for example, no watermark)."""
    if cfg['fake']:
        from fake_engine import FakeEngine
        eng = FakeEngine(delay=0.)
        voices = prepare(eng, warm_up=False)
        eng.delay = .3
        return eng, voices
    import torch
    dev = 'cuda:0' if cfg['device'] == 'cuda' else cfg['device']      # the engine needs a device index
    if dev == 'cpu':
        torch.set_num_threads(max(1, cfg['threads']))
    elif cfg['gpu_mem_gb'] > 0:
        idx = torch.device(dev).index or 0; total = torch.cuda.get_device_properties(idx).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1., cfg['gpu_mem_gb'] * 2 ** 30 / total), idx)
    torch.set_grad_enabled(False)
    sys.path.insert(0, str(Path(cfg['code']) / 'renderer-v5'))
    from engine import Engine          # importing engine.py installs the watermark on Engine.synth and Engine.synth_stream
    eng = Engine(device=dev)
    with torch.inference_mode():
        return eng, prepare(eng, warm_up=cfg['warmup'])


def worker_main(idx: int, tasks, results, cfg: dict) -> None:
    """One model copy. Reads (job_id, params); answers ('chunk' | 'done' | 'error', idx, job_id, payload, seconds).

    A streamed job sends its audio as 'chunk' messages while it is made; 'done' always carries the whole WAV."""
    _die_with_parent()
    try:
        eng, voices = load_engine(cfg)
    except Exception as e:
        results.put(('fatal', idx, None, f'{type(e).__name__}: {e}'[:300], 0.))
        return
    results.put(('ready', idx, None, None, 0.))
    while True:
        item = tasks.get()
        if item is None:
            return
        job_id, p = item
        t0 = time.monotonic()
        try:
            if cfg['fake']:
                eng.delay = p.get('fake_delay', .3)
                mode = contextlib.nullcontext()
            else:
                import torch
                mode = torch.inference_mode()
            pcm, facts = bytearray(), {}
            with mode:
                for kind, value in run(eng, voices, p):
                    if kind == 'done':
                        facts = value
                        continue
                    pcm += value
                    if p['stream']:
                        results.put(('chunk', idx, job_id, value, time.monotonic() - t0))
            results.put(('done', idx, job_id, (facts, wav(bytes(pcm))), time.monotonic() - t0))
            del pcm, value
        except Exception as e:  # keep the process alive; one bad request must not take a model copy down
            kind = classify(e)
            results.put(('error', idx, job_id, kind, time.monotonic() - t0))
            if kind[0] == 'watermark':                        # fail closed: this process stops and serves nothing more
                return
            if not cfg['fake'] and cfg['device'] != 'cpu':
                try:
                    import torch
                    torch.cuda.empty_cache()
                except Exception:
                    pass
        finally:
            del item, p


@dataclass
class Job:
    id: str
    ip: str
    params: dict
    created: float = field(default_factory=time.monotonic)
    status: str = 'queued'            # queued | running | done | error | cancelled
    result: dict | None = None
    audio: bytes = b''                # the finished WAV
    pcm: bytearray = field(default_factory=bytearray)      # a streamed job: the audio so far, until the WAV is there
    first_audio: float | None = None  # a streamed job: seconds from its start to its first audio
    error: str | None = None
    detail: str = ''
    worker: int | None = None
    started: float | None = None
    finished: float | None = None

    def pcm_after(self, n: int) -> bytes:
        """A streamed job: the 16-bit samples made so far, without the first n bytes."""
        return self.audio[WAV_HEADER + n:] if self.audio else bytes(self.pcm[n:])

    def close(self, status: str, error: str | None = None, detail: str = '') -> None:
        """The job has ended: keep its result, forget what the visitor sent."""
        self.status, self.error, self.detail, self.finished = status, error, detail, time.monotonic()
        self.params, self.pcm = scrub(self.params), bytearray()


class Changes:
    """Wakes the WebSockets when a job changes. Take `event` before looking at the job, then wait for that event: a change
    that happens while the news is being sent is then never missed."""

    def __init__(self):
        self.event = asyncio.Event()

    def notify(self):
        self.event.set(); self.event = asyncio.Event()

    @staticmethod
    async def wait(event: asyncio.Event, timeout: float) -> None:
        try:
            await asyncio.wait_for(event.wait(), timeout)
        except asyncio.TimeoutError:
            pass


class Pool:
    def __init__(self, s: Settings):
        self.s = s
        self.ctx = mp.get_context('spawn')
        self.results = self.ctx.Queue()
        self.tasks: list = []
        self.procs: list = []
        self.ready: set[int] = set()
        self.idle: set[int] = set()
        self.running: dict[int, Job] = {}
        self.pending: deque[Job] = deque()
        self.jobs: dict[str, Job] = {}
        self.ip_hits: dict[str, deque[float]] = {}
        gpu = s.device != 'cpu'
        self.sec_base = .3 if s.fake else 1. if gpu else 4.          # seconds per job, plus seconds per character
        self.sec_per_char = .01 if s.fake else .04 if gpu else .2
        self.counts = {'done': 0, 'error': 0, 'clone': 0, 'stream': 0, 'audio_seconds': 0.}
        self.fatal: str | None = None
        self.fails: list[int] = []
        self.respawn_at: list[float] = []
        self.changes: Changes | None = None
        self.loop: asyncio.AbstractEventLoop | None = None
        self._stop = threading.Event()

    def cfg(self) -> dict:
        s = self.s
        return {'code': s.code, 'device': s.device, 'threads': s.threads, 'gpu_mem_gb': s.gpu_mem_gb, 'fake': s.fake,
                'warmup': os.environ.get('TTS_WARMUP', '1') != '0'}

    def start(self, loop: asyncio.AbstractEventLoop):
        self.loop = loop; self.changes = Changes()
        for i in range(self.s.workers):
            self.tasks.append(self.ctx.Queue()); self.procs.append(None); self.fails.append(0); self.respawn_at.append(0.)
            self._spawn(i)
        threading.Thread(target=self._read_results, daemon=True).start()

    def _spawn(self, i: int):
        p = self.ctx.Process(target=worker_main, args=(i, self.tasks[i], self.results, self.cfg()), daemon=True)
        p.start(); self.procs[i] = p

    def stop(self):
        self._stop.set()
        for q in self.tasks:
            q.put(None)
        for p in self.procs:
            if p is not None: p.join(timeout=5)

    def _read_results(self):
        while not self._stop.is_set():
            try:
                msg = self.results.get(timeout=1)
            except queue.Empty:
                continue
            self.loop.call_soon_threadsafe(self._on_result, msg)

    def estimate(self, job: Job) -> float:
        return max(1., self.sec_base + self.sec_per_char * job.params['chars'])

    def _on_result(self, msg):
        kind, idx, job_id, out, secs = msg
        if kind == 'ready':
            self.ready.add(idx); self.idle.add(idx); self.fails[idx] = 0; self.fatal = None
        elif kind == 'fatal':
            self.fatal = out
            print(f'model process {idx} could not start: {out}', file=sys.stderr, flush=True)
        elif kind == 'chunk':
            job = self.running.get(idx)
            if job is not None and job.id == job_id:
                job.first_audio = secs if job.first_audio is None else job.first_audio
                job.pcm += out
                self.changes.notify()
            return
        else:
            job = self.running.pop(idx, None)
            if kind == 'error' and out[0] == 'watermark':
                self.ready.discard(idx)                         # that process has stopped; the watchdog restarts it
                print(f'model process {idx} returned audio without the watermark; stopped', file=sys.stderr, flush=True)
            else:
                self.idle.add(idx)
            if job is not None and job.id == job_id:
                chars = job.params['chars']
                if kind == 'done':
                    job.result, job.audio = out
                    job.close('done')
                    self.counts['done'] += 1; self.counts['audio_seconds'] += job.result['duration']
                    self.counts['clone'] += job.params['voice'] == 'clone'; self.counts['stream'] += job.params['stream']
                    self.sec_per_char = .8 * self.sec_per_char + .2 * max(0., secs - self.sec_base) / max(1, chars)
                    self._trim_audio()
                else:
                    job.close('error', MESSAGES[out[0]], out[1])
                    self.counts['error'] += 1
        self._dispatch()

    def _trim_audio(self):
        """Keep the audio of all visitors together under TTS_AUDIO_CACHE_MB; the oldest results go first."""
        cap = self.s.audio_cache_mb * 2 ** 20
        done = sorted((j for j in self.jobs.values() if j.audio), key=lambda j: j.finished or 0)
        total = sum(len(j.audio) for j in done)
        for j in done:
            if total <= cap:
                break
            total -= len(j.audio)
            j.audio, j.status, j.error = b'', 'error', '這段結果已經清掉了，請重新合成。'

    async def watchdog(self):
        while True:
            await asyncio.sleep(5)
            now = time.monotonic()
            for i, p in enumerate(self.procs):
                job = self.running.get(i)
                hung = job is not None and job.started is not None and now - job.started > self.s.job_timeout
                if p is not None and (hung or not p.is_alive()):
                    if p.is_alive():
                        p.kill()
                    p.join(timeout=5)                           # reap it, so no zombie is left behind
                    self.ready.discard(i); self.idle.discard(i)
                    if job is not None:
                        self.running.pop(i, None)
                        job.close('error', '這次合成太久了，請縮短文字再試。' if hung else MESSAGES['error'])
                    self.procs[i] = None
                    self.fails[i] += 1
                    self.respawn_at[i] = now + min(600., 5. * 2 ** min(self.fails[i] - 1, 7))
                    self.changes.notify()
                if self.procs[i] is None and now >= self.respawn_at[i] and not self._stop.is_set():
                    self.tasks[i] = self.ctx.Queue(); self._spawn(i)
            for jid in [j for j, job in self.jobs.items() if job.finished and now - job.finished > self.s.result_ttl]:
                self.jobs.pop(jid, None)
            for jid in [j for j, job in self.jobs.items() if job.status == 'queued' and now - job.created > 900]:
                self.cancel(jid)

    def _dispatch(self):
        while self.pending and self.idle:
            job = self.pending.popleft()
            if job.status != 'queued':
                continue
            i = min(self.idle); self.idle.discard(i)
            job.status, job.worker, job.started = 'running', i, time.monotonic()
            self.running[i] = job
            self.tasks[i].put((job.id, job.params))
        self.changes.notify()

    def admit(self, ip: str) -> tuple[int, str] | None:
        if not self.ready and self.fatal:
            return 503, '試用暫時無法使用，請稍後再來。'
        now = time.time()
        hits = self.ip_hits.setdefault(ip, deque())
        while hits and now - hits[0] > 3600:
            hits.popleft()
        if len(hits) >= self.s.ip_per_hour:
            return 429, '這一小時的試用次數已用完，請稍後再來。'
        if sum(1 for j in self.jobs.values() if j.ip == ip and j.status in ('queued', 'running')) >= self.s.ip_active:
            return 429, '你已經有一段正在合成，請等它完成。'
        if sum(1 for j in self.pending if j.status == 'queued') >= self.s.queue_max:
            return 429, '現在人太多，排隊已滿，請過幾分鐘再試。'
        return None

    def submit(self, job: Job):
        self.ip_hits.setdefault(job.ip, deque()).append(time.time())
        self.jobs[job.id] = job; self.pending.append(job)
        self._dispatch()

    def cancel(self, job_id: str):
        job = self.jobs.get(job_id)
        if job is not None and job.status == 'queued':
            job.close('cancelled')
            self.changes.notify()

    def ahead(self, job: Job) -> tuple[int, float]:
        """Place in line (1 = next) and the work queued up to and including this job, in seconds."""
        n, work = 0, 0.
        for j in self.pending:
            if j.status != 'queued':
                continue
            n += 1; work += self.estimate(j)
            if j is job:
                return n, work
        return 0, 0.

    def snapshot(self, job: Job) -> dict:
        d = {'type': 'status', 'id': job.id, 'status': job.status}
        lanes = max(1, len(self.ready))
        if job.status == 'queued':
            pos, work = self.ahead(job)
            busy = sum(max(0., self.estimate(j) - (time.monotonic() - (j.started or time.monotonic())))
                       for j in self.running.values()) / lanes
            d.update(position=pos, eta=round(busy + work / lanes))
        elif job.status == 'running':
            d.update(eta=round(max(1., self.estimate(job) - (time.monotonic() - (job.started or time.monotonic())))))
        elif job.status == 'done':
            d.update(seconds=round((job.finished or 0) - (job.started or 0), 2), audio=f'/api/jobs/{job.id}/audio',
                     **({'first_audio': round(job.first_audio, 2)} if job.first_audio is not None else {}),
                     **(job.result or {}))
        elif job.status == 'error':
            d.update(message=job.error, **({'detail': job.detail} if job.detail else {}))
        return d

    def status(self) -> dict:
        waiting = [j for j in self.pending if j.status == 'queued']; lanes = max(1, len(self.ready))
        return {'ready': len(self.ready), 'workers': self.s.workers, 'waiting': len(waiting), 'running': len(self.running),
                'eta': round(sum(self.estimate(j) for j in waiting) / lanes + self.sec_base),
                'hardware': 'cpu' if self.s.device == 'cpu' else 'gpu'}


# ---------------------------------------------------------------------------------------------- HTTP
pool = Pool(S)
app = FastAPI(title='BlueMagpie-TTS V2 demo', docs_url=None, redoc_url=None, openapi_url=None)
app.add_middleware(CORSMiddleware, allow_origins=S.allowed_origins, allow_methods=['GET', 'POST'], allow_headers=['*'])

MAX_BODY = S.limits().max_body()              # a recording of the longest length fits
TOO_BIG = '送出的內容太大了。錄音請剪短一點，文字請分段再試。'


@app.on_event('startup')
async def _startup():
    pool.start(asyncio.get_running_loop())
    asyncio.create_task(pool.watchdog())


@app.on_event('shutdown')
async def _shutdown():
    pool.stop()


@app.middleware('http')
async def _limits(request: Request, call_next):
    cl = request.headers.get('content-length')
    if cl is not None and cl.isdigit() and int(cl) > MAX_BODY:
        return JSONResponse({'detail': TOO_BIG}, status_code=413)
    resp = await call_next(request)
    resp.headers['X-Content-Type-Options'] = 'nosniff'
    resp.headers['Referrer-Policy'] = 'strict-origin-when-cross-origin'
    resp.headers['Permissions-Policy'] = 'camera=(), microphone=(self), geolocation=()'      # for the voice-cloning recorder
    return resp


def client_ip(headers, fallback: str) -> str:
    if S.trust_cf and headers.get('cf-connecting-ip'):
        return headers['cf-connecting-ip']
    return fallback


async def verify_turnstile(token: str, ip: str) -> bool:
    if not S.turnstile_secret:
        return True        # local testing, or pre-clearance: Cloudflare's WAF already checked the clearance cookie
    if not token:
        return False
    import httpx
    try:
        async with httpx.AsyncClient(timeout=8) as c:
            r = await c.post('https://challenges.cloudflare.com/turnstile/v0/siteverify',
                             data={'secret': S.turnstile_secret, 'response': token, 'remoteip': ip})
        return bool(r.json().get('success'))
    except Exception:
        return False


@app.get('/api/config')
async def config():
    # turnstileToken: every job needs a token of its own (a secret is set); without it, Cloudflare's clearance cookie is enough
    return {'turnstileSiteKey': S.turnstile_sitekey, 'turnstileToken': bool(S.turnstile_secret), 'gaId': S.ga_id,
            'hardware': 'cpu' if S.device == 'cpu' else 'gpu', **public_config(S.limits())}


@app.get('/api/status')
async def status():
    return pool.status()


async def read_body(request: Request, limit: int) -> bytearray:
    """Raw body into memory, stopped as soon as it passes `limit`."""
    cl = request.headers.get('content-length')
    if cl is not None and (not cl.isdigit() or int(cl) > limit):
        raise HTTPException(413, TOO_BIG)
    buf = bytearray()
    try:
        async for chunk in request.stream():
            if len(buf) + len(chunk) > limit:
                raise HTTPException(413, TOO_BIG)
            buf += chunk
    except ClientDisconnect:
        raise HTTPException(400, '連線中斷了，請再試一次。')
    return buf


@app.post('/api/jobs')
async def create_job(request: Request):
    """Body: JSON with the fields of synthesis.parse_request (text, lang, voice, description, seed, rate, ...) and turnstile."""
    ip = client_ip(request.headers, request.client.host if request.client else '?')
    body = await read_body(request, MAX_BODY)
    try:
        meta = json.loads(bytes(body).decode('utf-8'))
        assert isinstance(meta, dict)
    except Exception:
        raise HTTPException(400, '參數不正確，請重新整理頁面再試。')
    del body
    try:
        params = parse_request(meta, S.limits())
    except Reject as e:
        raise HTTPException(400, str(e))
    if S.fake and 'fake_delay' in meta:
        params['fake_delay'] = float(meta['fake_delay'])
    token = str(meta.get('turnstile', ''))
    del meta
    refused = pool.admit(ip)
    if refused:
        raise HTTPException(*refused)
    if not await verify_turnstile(token, ip):
        raise HTTPException(403, '安全驗證沒有通過，請重新整理頁面再試。')
    job = Job(id=secrets.token_urlsafe(12), ip=ip, params=params)
    pool.submit(job)
    return pool.snapshot(job)


@app.get('/api/jobs/{job_id}')
async def get_job(job_id: str):
    job = pool.jobs.get(job_id)
    if job is None:
        raise HTTPException(404, '找不到這筆合成，可能已過期。')
    return pool.snapshot(job)


@app.get('/api/jobs/{job_id}/audio')
async def get_audio(job_id: str, request: Request):
    """The WAV of a finished job, from memory. Supports one byte range (some players ask for it)."""
    job = pool.jobs.get(job_id)
    if job is None or not job.audio:
        raise HTTPException(404, '找不到這段聲音，可能已過期。')
    data, n = job.audio, len(job.audio)
    headers = {'Cache-Control': 'no-store', 'Accept-Ranges': 'bytes',
               'Content-Disposition': 'inline; filename="bluemagpie-tts-v2.wav"'}
    m = re.fullmatch(r'bytes=(\d*)-(\d*)', request.headers.get('range', '').strip())
    if m and (m.group(1) or m.group(2)):
        if m.group(1):
            a, b = int(m.group(1)), min(n - 1, int(m.group(2)) if m.group(2) else n - 1)
        else:
            a, b = max(0, n - int(m.group(2))), n - 1
        if a > b or a >= n:
            return Response(status_code=416, headers={'Content-Range': f'bytes */{n}'})
        return Response(data[a:b + 1], status_code=206, media_type='audio/wav',
                        headers={**headers, 'Content-Range': f'bytes {a}-{b}/{n}'})
    return Response(data, media_type='audio/wav', headers=headers)


@app.post('/api/jobs/{job_id}/cancel')
async def cancel_job(job_id: str):
    pool.cancel(job_id)
    return {'ok': True}


@app.websocket('/api/jobs/{job_id}/ws')
async def job_ws(ws: WebSocket, job_id: str):
    """JSON messages with the state of the job. A streamed job also sends its audio while it is made: binary messages, 16 kHz
    mono 16-bit samples, all of them before the 'done' message."""
    origin = ws.headers.get('origin')
    if origin and origin not in S.allowed_origins and origin.partition('://')[2] != ws.headers.get('host'):     # the page itself is always allowed
        await ws.close(code=1008); return
    await ws.accept()
    job = pool.jobs.get(job_id)
    if job is None:
        await ws.send_json({'type': 'status', 'id': job_id, 'status': 'error', 'message': '找不到這筆合成，可能已過期。'})
        await ws.close(); return

    async def read_client():
        try:
            while True:
                if await ws.receive_text() == 'cancel':
                    pool.cancel(job_id)
        except WebSocketDisconnect:
            pool.cancel(job_id)
        except Exception:
            pass

    reader = asyncio.create_task(read_client())
    last, sent, streamed = None, 0, job.params['stream']
    try:
        while not reader.done():
            changed, snap, audio = pool.changes.event, pool.snapshot(job), job.pcm_after(sent) if streamed else b''
            if audio:
                await ws.send_bytes(audio); sent += len(audio)
            if snap != last:
                await ws.send_json(snap); last = snap
            elif not audio:
                await ws.send_json({'type': 'ping'})      # Cloudflare drops idle WebSockets after about 100 s
            if snap['status'] in ('done', 'error', 'cancelled'):
                break
            await pool.changes.wait(changed, 20)
    except Exception:
        pass
    finally:
        reader.cancel()
        try:
            await ws.close()
        except Exception:
            pass


# ---------------------------------------------------------------------------------------------- web page
@app.get('/')
async def index():
    return FileResponse(HERE / 'web' / 'index.html', headers={'Cache-Control': 'no-cache'})


@app.get('/metrics')
async def metrics():
    """Counters in the Prometheus text format, for the host's monitoring and the monthly report to the sponsor."""
    st, c = pool.status(), pool.counts
    rows = [('workers_ready', st['ready']), ('jobs_waiting', st['waiting']), ('jobs_running', st['running']),
            ('jobs_done_total', c['done']), ('jobs_failed_total', c['error']),
            ('jobs_cloned_total', c['clone']), ('jobs_streamed_total', c['stream']),
            ('audio_seconds_total', round(c['audio_seconds'], 1)), ('seconds_per_char', round(pool.sec_per_char, 4))]
    return Response(''.join(f'bluemagpie_tts_demo_{k} {v}\n' for k, v in rows), media_type='text/plain; version=0.0.4')


@app.get('/healthz')
async def healthz():
    return Response('ok' if pool.ready else 'starting', status_code=200 if pool.ready else 503)
