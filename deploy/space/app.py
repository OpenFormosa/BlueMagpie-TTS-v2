"""BlueMagpie-TTS V2 on a Hugging Face Space with ZeroGPU: the same page and the same features as tts.openformosa.com.

The page is deploy/demo/web/index.html and the checks and engine calls are deploy/demo/synthesis.py; build.sh puts them next
to this file together with the engine's source (engine/). What differs is only the way in between: here the page talks to
Gradio's queue through the Gradio browser client (space.js), because ZeroGPU counts the GPU time of a visitor from the
headers that client sends.

ZeroGPU starts a process with a GPU for a request and has none the rest of the time. So the engine is built once, before
the first request, while `spaces` emulates CUDA; the process of a request is a fork of this one with the weights moved to
the GPU. Nothing a visitor sends is written to disk or logged by this program.

    /weights   the model repository, mounted read-only (README.md). It is gated, so visitors cannot read it
    HF_TOKEN   without that mount: secret of the Space, a read token of an account that has accepted the model's access form
    TTS_FAKE=1 tones instead of the model, to try the page anywhere (python app.py)
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CODE = Path(os.environ.get('TTS_CODE', HERE / 'engine'))
FAKE = os.environ.get('TTS_FAKE') == '1'
os.environ.setdefault('HF_HUB_DISABLE_TELEMETRY', '1')
os.environ.setdefault('GRADIO_ANALYTICS_ENABLED', 'False')
os.environ.pop('ZH2TW_URL', None)                       # the engine would send Taiwanese sentences to that server

import spaces  # noqa: E402  must come before torch

import base64  # noqa: E402
import contextlib  # noqa: E402
import json  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
from collections.abc import Iterator  # noqa: E402

import torch  # noqa: E402
from fastapi.responses import FileResponse, HTMLResponse  # noqa: E402
from gradio import Server  # noqa: E402

for p in (HERE, HERE.parent / 'demo'):                  # as built by build.sh, or run from the source tree
    if (p / 'synthesis.py').exists():
        sys.path.insert(0, str(p)); DEMO = p
        break
from synthesis import BAD_PARAMS, MESSAGES, WARM_UP, Limits, NoWatermark, Reject, classify, parse_request, prepare, public_config, run  # noqa: E402

LIM = Limits()
MOUNT = Path(os.environ.get('TTS_WEIGHTS', '/weights'))
ZERO = os.environ.get('SPACES_ZERO_GPU', '').lower() in ('1', 't', 'true')
TEXT_LM, TEXT_LM_COMMIT = 'OpenFormosa/barbet-1b-structured-sft', '25f6d3f1b6e0ce24e14c6f57ea12fc5d461df521'      # as deploy/demo/install.sh


# ---------------------------------------------------------------------------------------------- the engine, before any request
def fetch_weights() -> None:
    """Weights from the mounted model repository, or downloaded; the text encoder and the front-end models are public.
    AF_BUNDLE set: a bundle that is already there, with its own text encoder."""
    from huggingface_hub import snapshot_download
    assets = CODE / 'assets'
    if 'AF_BUNDLE' not in os.environ:
        if (MOUNT / 'renderer.safetensors').exists():
            os.environ['AF_BUNDLE'] = str(MOUNT)
        else:
            os.environ['AF_BUNDLE'] = snapshot_download('OpenFormosa/BlueMagpie-TTS-v2', local_dir=assets / 'BlueMagpie-TTS-v2',
                                                        ignore_patterns=['aligners/*', '*.md', 'samples/*'])
        lm = assets / 'barbet-1b-structured-sft'
        snapshot_download(TEXT_LM, revision=TEXT_LM_COMMIT, local_dir=lm)
        (lm / 'resolved_commit.txt').write_text(TEXT_LM_COMMIT + '\n')
    os.environ.pop('HF_TOKEN', None)                    # not needed any more
    subprocess.run([sys.executable, str(CODE / 'scripts/install_assets.py'), '--bundle', os.environ['AF_BUNDLE']], check=True)
    import spacy_pkuseg
    spacy_pkuseg.pkuseg(postag=True)                    # downloads its models on first use


def in_this_process(eng) -> None:
    """The text front end inside this process. The engine normally talks to a helper process, which a fork cannot share."""
    sys.path.insert(0, str(CODE / 'renderer-v6'))
    from frontend_cs import CSFrontend
    front = CSFrontend(spell_unknown=True)
    unsupported = sys.modules['engine'].Unsupported

    def frontend(text, overrides=()):
        key = text, json.dumps(overrides, ensure_ascii=False)
        if key not in eng.fe_cache:
            try:
                eng.fe_cache[key] = json.loads(json.dumps(front(text, overrides), ensure_ascii=False))
            except Exception as e:
                raise unsupported(f'front end cannot read {text!r}: {e}')
        return eng.fe_cache[key]
    eng.frontend = frontend


@contextlib.contextmanager
def set_device_ignored():
    """The text encoder's loader calls torch.cuda.set_device, which the emulation refuses. A request has one GPU, cuda:0, anyway."""
    before = torch.cuda.set_device
    if ZERO:
        torch.cuda.set_device = lambda device: None
    try:
        yield
    finally:
        torch.cuda.set_device = before


@contextlib.contextmanager
def no_gpu_yet():
    """Run the engine once before there is a GPU, so that everything that is loaded on first use is in memory when the process
    of a request is forked, and no visitor's GPU time is spent on it. The emulation computes on the CPU. It lacks three things the
    engine uses: random generators on the GPU, tensor.to(other tensor), and is_current_stream_capturing, which transformers asks
    at every forward. That one starts the real CUDA driver, which then remembers that there is no GPU, and every process forked
    afterwards fails with "No CUDA GPUs are available". The results are only good for throwing away."""
    if not ZERO:
        yield
        return
    generator, to, capturing = torch.Generator, torch.Tensor.to, torch.cuda.is_current_stream_capturing

    def like(x, *a, **k):
        return to(x, a[0].device, a[0].dtype, *a[1:], **k) if a and isinstance(a[0], torch.Tensor) else to(x, *a, **k)
    torch.Generator, torch.Tensor.to = lambda device=None: generator(), like
    torch.cuda.is_current_stream_capturing = lambda: False
    try:
        with torch.no_grad():
            yield
    finally:
        torch.Generator, torch.Tensor.to, torch.cuda.is_current_stream_capturing = generator, to, capturing


def load():
    if FAKE:
        from fake_engine import FakeEngine
        return FakeEngine()
    fetch_weights()
    sys.path.insert(0, str(CODE / 'renderer-v5'))
    from engine import Engine                            # importing engine.py installs the watermark
    with set_device_ignored():
        eng = Engine(device='cuda:0' if ZERO or torch.cuda.is_available() else 'cpu')
    in_this_process(eng)
    eng.cam = type(eng.cam)(1)                          # one thread means no thread pool, so it still works after a fork
    started = time.time()
    try:
        with no_gpu_yet():
            for text in WARM_UP[1:4]:
                eng.synth(text, description='臺北腔，語氣溫和', voice=[1.] * 192, seed=0, steps=1)
        print(f'loaded what is needed on first use in {time.time() - started:.0f} s', flush=True)
    except Exception as e:                               # not needed to run: the first request then loads it
        print(f'warm-up without a GPU failed: {type(e).__name__}: {e}', flush=True)
    eng.fe_cache.clear()
    return eng


torch.set_grad_enabled(False)
T0 = time.time()
ENG, VOICES, DOWN, FORKED_FROM = load(), None, False, os.getpid()
print(f'engine ready after {time.time() - T0:.0f} s', flush=True)


# ---------------------------------------------------------------------------------------------- one request
def after_fork() -> None:
    """Thread pools do not survive a fork: go on with one CPU thread."""
    global FORKED_FROM
    if FORKED_FROM != os.getpid():
        FORKED_FROM = os.getpid()
        torch.set_num_threads(1)


def gpu_seconds(p: dict, voices) -> int:
    """GPU time to reserve. ZeroGPU charges what is used, but stops a request at this limit and turns a visitor away who has less
    than this left. A sentence takes 1-2 s. The room is for a rough voice, because a chunk whose pitch breaks is rendered up to
    7 times (engine.PITCH_RETRIES), and for the first request, which also makes the preset voices."""
    return min(60, (10 if voices else 20) + p['chars'] // 8 + int(p['duration'] or 0) // 4)


@spaces.GPU(duration=gpu_seconds)
def on_gpu(p: dict, voices: dict | None):
    after_fork()
    torch.set_grad_enabled(False)
    with torch.inference_mode():
        if voices is None:                               # the first request since the start: the noise that makes the preset
            voices = prepare(ENG, warm_up=False)         # voices is drawn on the GPU, so that they are those of the website
            yield 'voices', voices
        t0, first = time.monotonic(), None
        try:
            for kind, value in run(ENG, voices, p):
                took = round(time.monotonic() - t0, 2)
                if kind == 'audio':
                    first = took if first is None else first
                    yield kind, value
                else:
                    yield kind, {**value, 'seconds': took, **({'first_audio': first} if p['stream'] else {})}
        except Exception as e:
            key, detail = classify(e)
            if key == 'markup':                          # their text cannot be read: a normal outcome
                yield 'error', (MESSAGES[key], detail)
                return
            # ZeroGPU ends this process and prints the error to the log of the Space, so say where it was, never the message:
            # that can hold the visitor's text.
            where = ''.join(traceback.format_tb(e.__traceback__))
            raise (NoWatermark if key == 'watermark' else RuntimeError)(
                f'{"out of memory, " if key == "oom" else ""}{type(e).__name__} at\n{where}') from None


def explain(e: Exception) -> tuple[str, str]:
    """An exception -> (message, detail) for the visitor."""
    name = type(e).__name__
    if 'Quota' in name and 'runs limit' in str(e):       # a visitor without a login gets a handful of runs, however short they are
        return ('沒有登入 Hugging Face 時，一天只能試幾次。請登入後從 huggingface.co/spaces/voidful/BlueMagpie-TTS-v2-Demo 打開再試，'
                '或改用 tts.openformosa.com。'), ''
    if 'Quota' in name or 'Credits' in name:
        return '今天的免費 GPU 時間用完了。登入 Hugging Face 帳號可以再多用幾分鐘，也可以改用 tts.openformosa.com。', ''
    if name == 'ZeroGPUQueueTimeout':
        return '現在用的人太多，還排不到 GPU。請過幾分鐘再試，或改用 tts.openformosa.com。', ''
    if name == 'ZeroGPUTaskAborted':
        return '這次合成太久，被中斷了。請縮短文字再試。', ''
    key, detail = classify(getattr(e, 'exception', None) or e)
    return MESSAGES[key], detail


def read(request: str) -> dict:
    """The page's JSON -> job parameters. Raises Reject."""
    if len(request) > LIM.max_body():
        raise Reject('送出的內容太大了。錄音請剪短一點，文字請分段再試。')
    try:
        meta = json.loads(request)
    except ValueError:
        meta = None
    if not isinstance(meta, dict):
        raise Reject(BAD_PARAMS)
    return parse_request(meta, LIM)


app = Server(title='BlueMagpie-TTS V2')


@app.api(name='synthesize', concurrency_limit=4)
def synthesize(request: str) -> Iterator[str]:
    """One synthesis. `request` is the JSON of synthesis.parse_request. Yields JSON: {"audio": base64 of 16 kHz mono 16-bit
    samples} once or, for a streamed request, many times, and {"status": "running" | "done" | "error", ...}."""
    global VOICES, DOWN

    def state(status, **more):
        return json.dumps({'status': status, **more}, ensure_ascii=False)
    try:
        if DOWN:
            raise NoWatermark
        p = read(request)
        yield state('running')
        for kind, value in on_gpu(p, VOICES):
            if kind == 'voices':
                VOICES = value
            elif kind == 'audio':
                yield json.dumps({'audio': base64.b64encode(value).decode()})
            elif kind == 'error':
                yield state('error', message=value[0], detail=value[1])
            else:
                yield state('done', **value)
    except Reject as e:
        yield state('error', message=str(e))
    except Exception as e:
        if type(e).__name__.startswith('ZeroGPU'):       # such as how many seconds were asked for and how many were left
            print(f'{type(e).__name__}: {e}', flush=True)
        message, detail = explain(e)
        if message == MESSAGES['watermark']:             # fail closed: nothing more is served until the Space is restarted
            DOWN = True
            print('audio without the watermark; stopped serving', flush=True)
        yield state('error', message=message, **({'detail': detail} if detail else {}))


# ---------------------------------------------------------------------------------------------- the page
def page() -> str:
    """The demo page, with the Gradio transport and what is different on a Space."""
    html = (DEMO / 'web/index.html' if (DEMO / 'web').exists() else DEMO / 'index.html').read_text()
    for a, b in {
        '<meta name="tts-api" content="">': '<script src="space.js"></script>',
        '你輸入的文字、錄音和合成的聲音只放在伺服器記憶體裡，不會存成檔案。錄音在合成完就丟掉。結果在記憶體多留 10 分鐘，讓你播放和下載，之後自動刪除。':
            '你輸入的文字、錄音和合成的聲音只用在這一次合成，這個程式不會把它們存成檔案。網頁與排隊由 Hugging Face 提供，適用他們的隱私權政策。',
        "Your text, recording and the audio stay in the server's memory and are never written to a file. The recording is dropped as soon as the audio is made. The audio is kept in memory for 10 minutes so you can play and download it.":
            'Your text, recording and the audio are used for this one request, and this program never writes them to a file. Hugging Face runs the page and the queue under its own privacy policy.',
        '線上試用的 GPU 由 <a href="https://zaoseq.com/" target="_blank" rel="noopener">造序科技</a> 免費提供。':
            '這裡的 GPU 由 Hugging Face ZeroGPU 提供，每個人每天有免費額度，沒有登入 Hugging Face 時只能試幾次。用完時可以改用 <a href="https://tts.openformosa.com/" target="_blank" rel="noopener">tts.openformosa.com</a>。',
        'The GPU for this demo is provided free of charge by &lt;a href=&quot;https://zaoseq.com/&quot; target=&quot;_blank&quot; rel=&quot;noopener&quot;&gt;ZaoSeq&lt;/a&gt;.':
            'The GPU here is Hugging Face ZeroGPU: everyone gets some free time each day, and only a few runs without a Hugging Face login. After that, use &lt;a href=&quot;https://tts.openformosa.com/&quot; target=&quot;_blank&quot; rel=&quot;noopener&quot;&gt;tts.openformosa.com&lt;/a&gt;.',
    }.items():
        if html.count(a) != 1:
            raise RuntimeError(f'the page no longer has {a[:40]!r} once')
        html = html.replace(a, b)
    return html


PAGE = page()


@app.get('/', response_class=HTMLResponse)
def index():
    return HTMLResponse(PAGE, headers={'Cache-Control': 'no-cache'})


@app.get('/space.js')
def space_js():
    return FileResponse(HERE / 'space.js', media_type='text/javascript', headers={'Cache-Control': 'no-cache'})


@app.get('/gradio-client.js')
def gradio_client():
    return FileResponse(HERE / 'gradio-client.js', media_type='text/javascript')


@app.get('/demo-config')
def demo_config():
    return {'hardware': 'gpu', **public_config(LIM)}


if __name__ == '__main__':
    app.launch(run_history=False, ssr_mode=False, show_error=False, footer_links=[])
