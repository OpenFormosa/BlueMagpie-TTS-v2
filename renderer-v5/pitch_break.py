"""Pitch breaks of a rendering: places inside a loud voiced stretch where the voice jumps to another pitch from one moment to the next.

The flow is causal and has no pitch input, so it can settle on one pitch at the start of a vowel and move to another in the middle of it.
That is heard as a voice crack.  Engine(pitch_retries=N) looks for such places after rendering a chunk and draws the noise around them again.

A break is a step of more than 3 semitones between two 5 ms frames, at most 18 dB below the loud parts of the clip and at least 30 ms
inside a voiced stretch (onsets and releases jump in real speech too).  Counted a little more strictly (3.5 semitones, 15 dB, with Praat),
there are per 10 s of such speech: in 93 English sentences read by people 1.1, in the same sentences from the renderer of 2026-12-24
without this check 3.1; in Mandarin 3.4 to 4.8 (mostly octave jumps of creaky voice) and 1.7.

NumPy only, about 10 ms per second of audio on one CPU thread.  The pitch track is the autocorrelation method of Boersma (1993), "Accurate
short-term analysis of the fundamental frequency and the harmonics-to-noise ratio of a sampled sound", with Praat's default costs."""
import numpy as np

SR, HOP, FLOOR, CEILING = 16000, 80, 60.0, 600.0       # 5 ms frames
SEMITONES, BELOW, EDGE = 3.0, 18.0, 6                  # the step; dB under the 95th percentile of the level; frames to either end of the voiced stretch
SILENCE, VOICING, OCTAVE = 0.03, 0.45, 0.01
JUMP, SWITCH = 0.35 * 2, 0.14 * 2                      # octave-jump and voicing-switch costs: Praat gives them per 10 ms
CANDIDATES = 15


def pitch(y):
    """waveform (16 kHz) -> (F0 in Hz per frame, 0 = unvoiced; the centre of every frame in samples)"""
    y = np.asarray(y, np.float64); size = int(round(3 / FLOOR * SR)) // 2 * 2; n = (len(y) - size) // HOP + 1
    if n < 3:
        return np.zeros(0), np.zeros(0, int)
    at = (len(y) - ((n - 1) * HOP + size)) // 2 + np.arange(n) * HOP; peak = np.abs(y - y.mean()).max() + 1e-12
    window = 0.5 - 0.5 * np.cos(2 * np.pi * (np.arange(size) + 0.5) / size); fft = 2048; first, last = int(SR / CEILING), int(np.ceil(SR / FLOOR)) + 1
    own = np.fft.irfft(np.abs(np.fft.rfft(window, fft)) ** 2)[:last + 2]; own = own / own[0]      # the autocorrelation of the window is divided out
    f0, score = np.zeros((n, CANDIDATES)), np.full((n, CANDIDATES), -1e9); lags = np.arange(max(first - 1, 1), last + 1); half = int(0.5 / FLOOR * SR)
    for a in range(0, n, 512):
        x = np.lib.stride_tricks.sliding_window_view(y, size)[at[a:a + 512]]; x = x - x.mean(1, keepdims=True)
        r = np.fft.irfft(np.abs(np.fft.rfft(x * window, fft)) ** 2)[:, :last + 2]; r = r / (r[:, :1] + 1e-12) / own
        level = np.abs(x[:, size // 2 - half:size // 2 + half]).max(1) / peak
        score[a:a + 512, 0] = VOICING + np.maximum(0, 2 - level / (SILENCE / (1 + VOICING)))      # candidate 0: unvoiced
        m, l, q = r[:, lags], r[:, lags - 1], r[:, lags + 1]; slope, bend = 0.5 * (q - l), 2 * m - l - q
        with np.errstate(divide='ignore', invalid='ignore'):                                       # a parabola through each local maximum
            lag = lags + slope / bend; top = m + 0.5 * slope * slope / bend
            ok = (m > l) & (m >= q) & (m > 0.5 * VOICING) & (SR / lag >= FLOOR) & (SR / lag <= CEILING)
        lag = np.where(ok, lag, 1.0); top = np.where(top > 1, 1 / np.where(ok, top, 1.0), top)
        s = np.where(ok, top - OCTAVE * np.log2(FLOOR * lag / SR), -1e9); best = np.argsort(-s, 1)[:, :CANDIDATES - 1]; row = np.arange(len(x))[:, None]
        f0[a:a + 512, 1:] = np.where(s[row, best] > -1e8, SR / lag[row, best], 0); score[a:a + 512, 1:] = s[row, best]
    octave, voiced = np.log2(np.maximum(f0, 1)), f0 > 0; back = np.zeros((n, CANDIDATES), int); c = score[0].copy(); each = np.arange(CANDIDATES)
    for t in range(1, n):                                                                          # the cheapest path through the candidates
        now, then = voiced[t][:, None], voiced[t - 1][None]
        z = c[None] - np.where(now & then, JUMP * np.abs(octave[t][:, None] - octave[t - 1][None]), np.where(now != then, SWITCH, 0.0))
        back[t] = z.argmax(1); c = z[each, back[t]] + score[t]
    path = np.zeros(n, int); path[-1] = c.argmax()
    for t in range(n - 1, 0, -1):
        path[t - 1] = back[t, path[t]]
    return f0[np.arange(n), path], at + size // 2


def level(y, at=None):
    """the level in dB in a window of 32 ms around the samples `at` (None: every 5 ms)"""
    y = np.asarray(y, np.float64); w = np.hanning(513)[1:]; power = np.lib.stride_tricks.sliding_window_view(np.pad(y * y, 256), 512)
    return 10 * np.log10(power[np.arange(0, len(y), HOP) if at is None else at] @ (w / w.sum()) + 1e-12)


def pitch_breaks(y):
    """[(sample, size of the step in semitones)] of the pitch breaks of waveform y (16 kHz), in order"""
    y = np.asarray(y, np.float64); f0, at = pitch(y)
    if not len(f0):
        return []
    now, loud = level(y, at), np.percentile(level(y), 95) - BELOW
    edge = np.flatnonzero(np.diff(np.r_[0, (f0 > 0).astype(int), 0])); inside = np.zeros(len(f0), bool)
    for a, b in zip(edge[0::2], edge[1::2]):
        inside[a + EDGE:max(a + EDGE, b - EDGE)] = True
    step = np.abs(np.diff(12 * np.log2(np.maximum(f0, 1))))
    k = np.flatnonzero((step > SEMITONES) & inside[1:] & inside[:-1] & (now[1:] > loud))
    return [(int(at[i + 1]), float(step[i])) for i in k]



def severity(breaks):
    """the steps of pitch_breaks added up, in semitones: 0 = no break, less = better"""
    return sum(size for _, size in breaks)


if __name__ == '__main__':          # python pitch_break.py a.wav b.wav: the breaks of each file; without files, a self-test on synthetic tones
    import sys
    if sys.argv[1:]:
        import soundfile as sf
        import soxr
        for name in sys.argv[1:]:
            y, sr = sf.read(name, always_2d=True); print(name, [f'{x / SR:.2f} s: {size:.1f} semitones' for x, size in pitch_breaks(soxr.resample(y.mean(1), sr, SR))])
    else:
        t = np.arange(2 * SR) / SR; tone = lambda f: 0.1 * sum(np.sin(2 * np.pi * k * np.cumsum(f) / SR) / k for k in range(1, 16))
        for base in (110, 200):
            for step in (3, 4, 5, 7, -3, -4, -5):                                                  # a sudden step: found within 10 ms of where it is
                got = pitch_breaks(tone(np.where(t < 1, base, base * 2 ** (step / 12)))); assert len(got) == (abs(step) > SEMITONES) and all(abs(x - SR) <= 2 * HOP and abs(size - abs(step)) < 0.5 for x, size in got), (base, step, got)
            for ms in (20, 40, 80):                                                                # the same change as a glide is speech
                assert not pitch_breaks(tone(base * 2 ** (5 / 12 * np.clip((t - 1) / (ms / 1000), 0, 1)))), (base, ms)
        print('ok')
