"""BlueMagpie-TTS watermark.

Every waveform returned by Engine.synth / Engine.synth_stream carries a watermark before it reaches
the caller.  To have a clip checked, e-mail it to hello@openformosa.com.

The watermark component (MIT license, see NOTICE.md) ships inside the model bundle (watermark/generator.pth).
"""
import contextlib, os, threading
import numpy as np
import torch

SR = 16000
MODEL_ID = 0xB202
INFO = dict(note='AI-generated speech')

_lock = threading.Lock()
_models = {}
_depth = threading.local()             # nested synth() calls watermark only once


def _bits(value, n=16):
    return torch.tensor([[(value >> (n - 1 - i)) & 1 for i in range(n)]], dtype=torch.int32)


def _path(name, card):
    root = os.environ.get('AF_BUNDLE') or os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'assets', 'BlueMagpie-TTS-v2')      # same default as common.G
    p = os.path.join(root, 'watermark', name)
    return p if os.path.isfile(p) else card


def generator(device='cpu'):
    with _lock:
        if 'gen' not in _models:
            from audioseal import AudioSeal
            _models['gen'] = AudioSeal.load_generator(_path('generator.pth', 'audioseal_wm_16bits'), nbits=16).eval()
        return _models['gen'].to(device)


@torch.no_grad()
def apply(y, device='cpu'):
    """Return y (1-D float array at 16 kHz) with the watermark added."""
    x = torch.as_tensor(np.asarray(y, np.float32), device=device).view(1, 1, -1)
    if x.shape[-1] == 0:
        return np.asarray(y, np.float32)
    g = generator(device)
    with _eager():
        wm = g.get_watermark(x, SR, message=_bits(MODEL_ID).to(device))
    return (x + wm).clamp_(-1, 1).view(-1).cpu().numpy()


def _eager():
    """AudioSeal wraps its encoder in torch.compile.  Every new input length recompiles (until torch's recompile limit), so the
    compiled path is slower for speech of varying length: on CPU 150-630 ms per call against 90-150 ms eagerly for 5-11 s clips, on
    CUDA 12 s for the first call against 8 ms; on MPS the Inductor kernels fail to build.  The watermark is the same either way."""
    try:
        from audioseal.libs.moshi.utils.compile import no_compile
        return no_compile()
    except ImportError:
        return contextlib.nullcontext()


def install(Engine):
    """Patch Engine so every public output is watermarked exactly once."""
    raw_synth, raw_stream = Engine.synth, Engine.synth_stream

    def synth(self, *a, **k):
        if getattr(_depth, 'n', 0):
            return raw_synth(self, *a, **k)
        _depth.n = 1
        try:
            y, info = raw_synth(self, *a, **k)
        finally:
            _depth.n = 0
        return apply(y, getattr(self, 'wm_device', 'cpu')), dict(info, watermark=INFO)

    def synth_stream(self, *a, **k):
        if getattr(_depth, 'n', 0):
            yield from raw_stream(self, *a, **k)
            return
        it = raw_stream(self, *a, **k)
        while True:
            _depth.n = 1                         # set only while the engine runs, never while the caller holds a chunk
            try:
                y = next(it)
            except StopIteration:
                return
            finally:
                _depth.n = 0
            yield apply(y, getattr(self, 'wm_device', 'cpu'))

    synth.__doc__, synth_stream.__doc__ = raw_synth.__doc__, raw_stream.__doc__
    Engine.synth, Engine.synth_stream = synth, synth_stream
    return Engine
