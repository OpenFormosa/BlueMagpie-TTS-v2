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
N_FFT, HOP, BANDS = 512, 128, 22         # analysis of _under_speech: 32 ms frames, 8 ms hop, critical bands
OFFSET, UP, DOWN = -4.0, -10.0, 25.0     # dB: level allowed in the band of the speech, slope per band above it and below it
FLOOR = 1e-13                            # power below which nothing is audible; keeps silence finite
FRAME = 320                              # samples the generator advances by: its output depends on where its input starts on this grid
CONTEXT, AHEAD = SR // 2, 2 * FRAME      # a streamed block is watermarked with this much audio before it and after it (_Stream)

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


def _bands(device):
    """(critical band x frequency bin) membership and the (band x band) spread of masking, as float32 matrices"""
    f = np.arange(N_FFT // 2 + 1) * SR / N_FFT
    z = np.clip(np.floor(13 * np.arctan(0.00076 * f) + 3.5 * np.arctan((f / 7500) ** 2)), 0, BANDS - 1)
    member = (z == np.arange(BANDS)[:, None]).astype(np.float32)
    d = np.arange(BANDS)[:, None] - np.arange(BANDS)[None]
    spread = 10 ** ((np.where(d >= 0, UP * d, DOWN * d) + OFFSET) / 10)
    return torch.from_numpy(member).to(device), torch.from_numpy(spread.astype(np.float32)).to(device)


def _under_speech(x, wm):
    """Turn the watermark down, band by band and frame by frame, wherever it would rise above what the speech x masks."""
    member, spread = _bands(x.device)
    win = torch.hann_window(N_FFT, device=x.device)
    n = x.shape[-1]
    pad = lambda v: torch.nn.functional.pad(v, (0, max(0, N_FFT - n)))          # clips shorter than one frame
    X, W = (torch.stft(pad(v), N_FFT, HOP, window=win, pad_mode='constant', return_complex=True) for v in (x, wm))
    scale = win.sum() ** 2
    mask = spread @ (member @ (X.abs() ** 2 / scale)) + FLOOR
    mask = -torch.nn.functional.max_pool1d(-mask[None], 3, 1, 1)[0]                # least of the neighbouring frames: nothing ahead of an onset
    gain = (mask / (member @ (W.abs() ** 2 / scale)).clamp_min(1e-20)).sqrt().clamp_max(1)
    return torch.istft(W * (member.T @ gain), N_FFT, HOP, window=win, length=max(n, N_FFT))[:n]


@torch.no_grad()
def apply(y, device='cpu'):
    """Return y (1-D float array at 16 kHz) with the watermark added."""
    x = torch.as_tensor(np.asarray(y, np.float32), device=device).view(1, 1, -1)
    if x.shape[-1] == 0:
        return np.asarray(y, np.float32)
    g = generator(device)
    with _eager():
        wm = g.get_watermark(x, SR, message=_bits(MODEL_ID).to(device))
    wm = _under_speech(x[0, 0], wm[0, 0])
    return (x + wm).clamp_(-1, 1).view(-1).cpu().numpy()


class _Stream:
    """The watermark of audio that arrives in blocks.

    apply() on every block alone starts the watermark afresh each time: it comes out 1 to 7 dB louder than on the clip made in one go
    and leaves an edge at every seam.  Here a block is watermarked together with the CONTEXT samples before it and AHEAD samples
    after it, and the input always starts on the generator's FRAME grid counted from the first sample of the stream.  The blocks
    then carry the watermark of the whole clip (to about -20 dB of the watermark itself; the generator remembers further back).
    AHEAD samples are held back until the engine has made what follows them, so a block leaves 40 ms later in the audio; the
    stream as a whole has the same samples and the same length."""

    def __init__(self, device='cpu'):
        self.device = device
        self.past = np.zeros(0, np.float32)      # audio already sent, the last CONTEXT (+ FRAME) samples of it
        self.held = np.zeros(0, np.float32)      # audio received and not sent yet
        self.sent = 0                            # samples sent so far

    def push(self, y, last=False):
        """Take the next block of plain audio, return the watermarked samples that can be sent now (possibly none)."""
        buf = np.concatenate([self.held, np.asarray(y, np.float32).reshape(-1)])
        n = len(buf) if last else max(0, len(buf) - AHEAD)
        if n == 0:
            self.held = buf
            return buf[:0]
        c = min(len(self.past), CONTEXT + self.sent % FRAME)
        c -= (c - self.sent) % FRAME             # the input of the generator starts on the grid
        out = apply(np.concatenate([self.past[len(self.past) - c:], buf]), self.device)[c:c + n]
        self.past = np.concatenate([self.past, buf[:n]])[-(CONTEXT + FRAME):]
        self.held = buf[n:]
        self.sent += n
        return out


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
        marked = _Stream(getattr(self, 'wm_device', 'cpu'))
        while True:
            _depth.n = 1                         # set only while the engine runs, never while the caller holds a chunk
            try:
                y = next(it)
            except StopIteration:
                y = None
            finally:
                _depth.n = 0
            out = marked.push(y, last=False) if y is not None else marked.push(np.zeros(0, np.float32), last=True)
            if len(out):
                yield out
            if y is None:
                return

    synth.__doc__, synth_stream.__doc__ = raw_synth.__doc__, raw_stream.__doc__
    Engine.synth, Engine.synth_stream = synth, synth_stream
    return Engine
