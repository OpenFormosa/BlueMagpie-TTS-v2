"""Pitch breaks of a rendering: places inside a loud vowel where the voice suddenly jumps to another pitch.

The flow is causal and has no pitch input, so it can settle on one pitch at the start of a vowel and move to another in the middle of it.
That is heard as a voice crack.  Engine(pitch_retries=N) looks for such places after rendering a chunk and draws the noise around them again.

Three rules, all for places at most 18 dB below the loud parts of the clip.  A place that any of them finds is a break:
  - steps(): more than 3 semitones between two 5 ms frames, at least 30 ms inside a voiced stretch (onsets and releases jump in real speech
    too).  Counted a little more strictly (3.5 semitones, 15 dB, with Praat), there are per 10 s of such speech: in 93 English sentences read
    by people 1.1, in the same sentences from the renderer of 2026-12-24 without this check 3.1; in Mandarin 3.4 to 4.8 (mostly octave jumps
    of creaky voice) and 1.7.
  - jumps(): more than 3 semitones within 20 ms, one latent frame.  A person needs at least 124 ms for 4 semitones (Xu and Sun, 2002,
    "Maximum speed of pitch change and how it may relate to speech").  But the pitch also moves this fast in a falling tone and next to a
    consonant, in recordings of people as well.  So a jump only counts if the voice stays at the new pitch and the level goes on as before.
    Per minute of audio, in the same English sentences: people 0.4, the renderer without any check 8.0.
  - sudden(): the same jumps, and moves of more than 2 semitones within 10 ms, in a finer track: windows of 13 ms, every 2.5 ms.  Where the
    voice breaks it is irregular for an instant.  Windows of 50 ms then find no pitch, the break looks like the end of one voiced stretch and
    the start of the next, and the two rules above keep away from both.  The finer track goes on through it.  It also shows the small sudden
    steps, mostly where a nasal or a liquid meets a vowel.  A slow move of 2 semitones is hardly noticed in speech ('t Hart, 1981,
    "Differential sensitivity to pitch distance, particularly in speech"), but people almost never make such a sudden one: with Praat 0.5 per
    minute, the renderer without any check 9.3.

NumPy only, about 35 ms per second of audio on one CPU thread.  pitch() is the autocorrelation method of Boersma (1993), "Accurate short-term
analysis of the fundamental frequency and the harmonics-to-noise ratio of a sampled sound", fine() Praat's cross-correlation method, both with
Praat's default costs."""
import numpy as np

SR, HOP, FLOOR, CEILING = 16000, 80, 60.0, 600.0       # 5 ms frames
SEMITONES, BELOW, EDGE = 3.0, 18.0, 6                  # the step; dB under the 95th percentile of the level; frames to either end of the voiced stretch
SILENCE, VOICING, OCTAVE = 0.03, 0.45, 0.01
JUMP, SWITCH = 0.35 * 2, 0.14 * 2                      # octave-jump and voicing-switch costs: Praat gives them per 10 ms
FINE_HOP, FINE_FLOOR = 40, 75.0                        # fine(): 2.5 ms frames
FINE_RULES = ((8, 3.0, 18.0), (4, 2.0, 12.0))          # sudden(): the pitch moves within so many of these frames by more than so many semitones, at most so many dB under the loud parts,
FINE_EDGE, FINE_OCTAVE = 18, 9.5                       # so many frames inside a voiced stretch; more semitones than that are an error of the track
CANDIDATES = 15
WITHIN, SUDDEN = 0.021, 0.7                            # jumps(): the pitch moves by more than SEMITONES within WITHIN seconds, and that is at least the part SUDDEN of a move that lasts,
DIP, RISE = 3.0, 6.0                                   # while the vowel goes on: at most so many dB of a dip there, and of a difference between before and after
ALIKE, ENDS, OCTAVES = 0.6, 0.015, 7.0                 # not looked at: cycles that hardly repeat, the first and last seconds of a voiced stretch, steps of octaves and creak


def _follow(block, n, floor, per):
    """F0 per frame, 0 = unvoiced: the cheapest path through the peaks of the correlation.  block(a) -> (frames a .. a + 511 x lags, how loud each frame is,
    against the loudest sample of the clip); floor in Hz; the costs of the path are multiplied by `per`"""
    f0, score = np.zeros((n, CANDIDATES)), np.full((n, CANDIDATES), -1e9)
    for a in range(0, n, 512):
        r, loud = block(a); lags = np.arange(int(SR / CEILING) - 1, r.shape[1] - 1)
        score[a:a + 512, 0] = VOICING + np.maximum(0, 2 - loud / (SILENCE / (1 + VOICING)))       # candidate 0: unvoiced
        m, l, q = r[:, lags], r[:, lags - 1], r[:, lags + 1]; slope, bend = 0.5 * (q - l), 2 * m - l - q
        with np.errstate(divide='ignore', invalid='ignore'):                                       # a parabola through each local maximum
            lag = lags + slope / bend; top = m + 0.5 * slope * slope / bend
            ok = (m > l) & (m >= q) & (m > 0.5 * VOICING) & (SR / lag >= floor) & (SR / lag <= CEILING)
        lag = np.where(ok, lag, 1.0); top = np.where(top > 1, 1 / np.where(ok, top, 1.0), top)
        s = np.where(ok, top - OCTAVE * np.log2(floor * lag / SR), -1e9); best = np.argsort(-s, 1)[:, :CANDIDATES - 1]; row = np.arange(len(r))[:, None]
        f0[a:a + 512, 1:] = np.where(s[row, best] > -1e8, SR / lag[row, best], 0); score[a:a + 512, 1:] = s[row, best]
    # where `unvoiced` beats the rest by more than two switches the path goes through it, whatever comes before and after: the pieces between such frames are followed at once, the longest first
    jump, switch = JUMP * per, SWITCH * per; cut = np.unique(np.r_[0, np.flatnonzero(score[:, 0] - score[:, 1:].max(1) > 2 * switch), n - 1])
    order = np.argsort(-np.diff(cut), kind='stable'); start, size = cut[:-1][order], np.diff(cut)[order]; octave, voiced = np.log2(np.maximum(f0, 1)), f0 > 0; back = np.zeros((n, CANDIDATES), int); c = score[start]
    going = [int(np.searchsorted(-size, -t, 'right')) for t in range(size[0] + 1)]                 # so many pieces have t steps or more
    for t in range(1, size[0] + 1):
        k = going[t]; i = start[:k] + t; now, then = voiced[i][:, :, None], voiced[i - 1][:, None]
        z = c[:k, None] - np.where(now & then, jump * np.abs(octave[i][:, :, None] - octave[i - 1][:, None]), np.where(now != then, switch, 0.0))
        back[i] = z.argmax(2); c[:k] = z.max(2) + score[i]
    path = np.zeros(n, int); path[start + size] = c.argmax(1)
    for t in range(size[0], 0, -1):
        i = start[:going[t]] + t; path[i - 1] = back[i, path[i]]
    return f0[np.arange(n), path]


def pitch(y):
    """waveform (16 kHz) -> (F0 in Hz per frame, 0 = unvoiced; the centre of every frame in samples).  Autocorrelation in windows of 50 ms, every 5 ms"""
    y = np.asarray(y, np.float64); size = int(round(3 / FLOOR * SR)) // 2 * 2; n = (len(y) - size) // HOP + 1
    if n < 3:
        return np.zeros(0), np.zeros(0, int)
    at = (len(y) - ((n - 1) * HOP + size)) // 2 + np.arange(n) * HOP; peak = np.abs(y - y.mean()).max() + 1e-12; half = int(0.5 / FLOOR * SR)
    window = 0.5 - 0.5 * np.cos(2 * np.pi * (np.arange(size) + 0.5) / size); fft = 1080; lags = int(np.ceil(SR / FLOOR)) + 3
    own = np.fft.irfft(np.abs(np.fft.rfft(window, fft)) ** 2, fft)[:lags]; own = own / own[0]           # the autocorrelation of the window is divided out

    def block(a):
        x = np.lib.stride_tricks.sliding_window_view(y, size)[at[a:a + 512]]; x = x - x.mean(1, keepdims=True); r = np.fft.irfft(np.abs(np.fft.rfft(x * window, fft)) ** 2, fft)[:, :lags]
        return r / (r[:, :1] + 1e-12) / own, np.abs(x[:, size // 2 - half:size // 2 + half]).max(1) / peak
    return _follow(block, n, FLOOR, 1), at + size // 2


def fine(y):
    """like pitch(), but a cross-correlation of windows of 13 ms, every 2.5 ms"""
    y = np.asarray(y, np.float64); w = int(SR / FINE_FLOOR); lags = int(np.ceil(SR / FINE_FLOOR)) + 3; n = (len(y) - w - lags) // FINE_HOP + 1
    if n < 3:
        return np.zeros(0), np.zeros(0, int)
    at = np.arange(n) * FINE_HOP; centre = at + (w + 100) // 2; x0 = y - y.mean(); peak = np.abs(x0).max() + 1e-12; half = w // 2
    power = np.r_[0, np.cumsum(y * y)]; near = np.lib.stride_tricks.sliding_window_view(np.pad(x0, half), 2 * half)

    def block(a):
        s = at[a:a + 512]; x = np.lib.stride_tricks.sliding_window_view(y, w + lags)[s]; q = s[:, None] + np.arange(lags)
        r = np.fft.irfft(np.conj(np.fft.rfft(x[:, :w], 432)) * np.fft.rfft(x, 432), 432)[:, :lags]
        return r / np.sqrt(np.maximum((power[s + w] - power[s])[:, None] * (power[q + w] - power[q]), 1e-20)), np.abs(near[centre[a:a + 512]]).max(1) / peak
    return _follow(block, n, FINE_FLOOR, HOP / FINE_HOP), centre


def level(y, at=None):
    """the level in dB in a window of 32 ms around the samples `at` (None: every 5 ms)"""
    y = np.asarray(y, np.float64); w = np.hanning(513)[1:]; power = np.lib.stride_tricks.sliding_window_view(np.pad(y * y, 256), 512)
    return 10 * np.log10(power[np.arange(0, len(y), HOP) if at is None else at] @ (w / w.sum()) + 1e-12)


def loudness(y):
    """the 95th percentile of the level in dB"""
    return np.percentile(level(y), 95)


def steps(y, f0, at, loud=None):
    """[(sample, semitones)] of the steps between two frames, given pitch(y).  loud: loudness(y), if it is known"""
    now, loud = level(y, at), (loudness(y) if loud is None else loud) - BELOW; edge = np.flatnonzero(np.diff(np.r_[0, (f0 > 0).astype(int), 0])); inside = np.zeros(len(f0), bool)
    for a, b in zip(edge[0::2], edge[1::2]):
        inside[a + EDGE:max(a + EDGE, b - EDGE)] = True
    step = np.abs(np.diff(12 * np.log2(np.maximum(f0, 1))))
    return [(int(at[i + 1]), float(step[i])) for i in np.flatnonzero((step > SEMITONES) & inside[1:] & inside[:-1] & (now[1:] > loud))]


def cycles(y, f0, at, a, b, first):
    """the glottal cycles in the voiced frames a .. b -> (one mark per cycle, in samples; how well each cycle repeats in the next, -1 .. 1).
    The first mark is the largest peak near frame `first`; the next one is where the waveform around the last one repeats best."""
    period = SR / np.maximum(f0, 1.0); half = int(period[first] / 2) + 1; lo = max(0, at[first] - half)
    found, alike = {0: float(lo + np.abs(y[lo:at[first] + half]).argmax())}, {}
    for way in (1, -1):
        k, m = 0, found[0]
        while True:
            i = int((m - at[0]) / HOP); j = min(max(i, a), b); reach = i + way * int(period[j] / HOP)      # frames from here to about the next cycle
            near = period[max(a, min(i, reach) - 3):max(a, min(b, max(i, reach) + 4) + 1)]
            if not len(near):
                break
            short, long = int(near.min() / 1.08), int(np.ceil(near.max() * 1.08)); w = max(int(np.median(near) / 2), 12); c = int(round(m))
            s0, s1 = (c + short - w, c + long + w + 1) if way > 0 else (c - long - w, c - short + w + 1)
            if min(c - w, s0) < 0 or max(c + w + 1, s1) > len(y):
                break
            x = y[c - w:c + w + 1]; z = np.lib.stride_tricks.sliding_window_view(y[s0:s1], 2 * w + 1)
            r = z @ x / np.sqrt((z * z).sum(1) * (x @ x) + 1e-12); best = int(r.argmax()); shift = 0.0
            if 0 < best < len(r) - 1 and (bend := 2 * r[best] - r[best - 1] - r[best + 1]) > 1e-9:
                shift = 0.5 * (r[best + 1] - r[best - 1]) / bend               # a parabola through the best place
            m = s0 + w + best + shift + (m - c)
            if not at[a] - HOP <= m <= at[b] + HOP:
                break
            k += way; found[k] = m; alike[min(k, k - way)] = float(r[best])
    order = sorted(found)
    return np.array([found[k] for k in order]), np.array([alike[k] for k in order[:-1]])


def jumps(y, f0, at, loud=None):
    """[(sample, semitones)] of the jumps that take up to 20 ms, given pitch(y).  Read from the glottal cycles, because the 50 ms windows of pitch() smear them"""
    now, loud = level(y, at), (loudness(y) if loud is None else loud) - BELOW; edge = np.flatnonzero(np.diff(np.r_[0, (f0 > 0).astype(int), 0])); out = []
    for a, b in zip(edge[0::2], edge[1::2] - 1):                                                   # a voiced stretch
        track = 12 * np.log2(f0[a:b + 1])
        if b - a < 2 * EDGE or np.abs(track[4:] - track[:-4]).max() < SEMITONES / 2:
            continue                                                                               # short, or nothing fast in it
        marks, alike = cycles(y, f0, at, a, b, a + int(now[a:b + 1].argmax()))
        if len(marks) < 10:
            continue
        t, s = (marks[1:] + marks[:-1]) / 2 / SR, 12 * np.log2(SR / np.diff(marks)); same = alike > ALIKE
        same[1:-1] |= same[:-2] & same[2:]                                                         # a single odd cycle may be the jump itself
        good = same & (np.interp(t * SR, at, now) > loud) & (t > marks[0] / SR + ENDS) & (t < marks[-1] / SR - ENDS)
        good[1:] &= np.abs(np.diff(s)) < OCTAVES; ends = np.flatnonzero(np.diff(np.r_[0, good.astype(int), 0]))
        for i, j in zip(ends[0::2], ends[1::2]):
            if j - i < 8:
                continue
            u, v = t[i:j], s[i:j].copy(); v[1:-1] = np.median(np.stack([v[:-2], v[1:-1], v[2:]]), 0); fast = np.zeros(len(v), int)
            far = np.where(np.abs(u[:, None] - u) < WITHIN, np.abs(v[:, None] - v), 0)
            for p, q in zip(*np.nonzero(np.triu(far > SEMITONES))):
                fast[p + 1:q + 1] = 1                                                              # fast[g]: part of a fast move from cycle g - 1 to g
            here = np.flatnonzero(np.diff(np.r_[0, fast, 0]))
            for p, q in zip(here[0::2], here[1::2]):
                k = p + int(np.abs(np.diff(v[p - 1:q])).argmax()); x = (u[k - 1] + u[k]) / 2; most = far[p - 1:q].max()
                before, after = v[(u > x - 0.04) & (u < x - 0.005)], v[(u > x + 0.005) & (u < x + 0.04)]
                size = abs(np.median(after) - np.median(before)) if min(len(before), len(after)) > 1 else 0
                if not SEMITONES < size <= most / SUDDEN:
                    continue                                                                       # it comes back, or goes on: a falling tone
                around = level(y, np.clip(int(x * SR) + np.arange(-640, 641, 40), 0, len(y) - 1)); left, there, right = around[:11].max(), around[8:25].min(), around[22:].max()
                if min(left, right) - there <= DIP and abs(right - left) <= RISE:                  # else a consonant
                    out.append((int(x * SR), float(size)))
    return out


def sudden(y, f0, at, loud=None):
    """[(sample, semitones)] of the jumps in the finer track, given fine(y)"""
    now, loud = level(y, at), loudness(y) if loud is None else loud; edge = np.flatnonzero(np.diff(np.r_[0, (f0 > 0).astype(int), 0])); out = []
    for a, b in zip(edge[0::2], edge[1::2]):                                                       # a voiced stretch
        if b - a <= 2 * FINE_EDGE:
            continue
        s, here = 12 * np.log2(f0[a:b]), now[a:b]
        for within, semitones, below in FINE_RULES:
            h = within // 2; move = np.zeros(b - a); move[h:-h] = np.abs(s[within:] - s[:-within]); move[:FINE_EDGE] = move[-FINE_EDGE:] = 0
            fast = np.flatnonzero(np.diff(np.r_[0, ((move > semitones) & (here > loud - below)).astype(int), 0]))
            for p, q in zip(fast[0::2], fast[1::2]):
                k = p + int(move[p:q].argmax()); size = abs(np.median(s[k + h:min(b - a - 6, k + 17)]) - np.median(s[max(6, k - 16):k - h + 1]))      # the pitch in the 40 ms after and before
                left, there, right = here[max(0, k - 16):k - 5].max(), here[k - 8:k + 9].min(), here[k + 6:k + 17].max()
                if semitones < size <= move[k] / SUDDEN and size < FINE_OCTAVE and min(left, right) - there <= DIP and abs(right - left) <= RISE:
                    out.append((int(at[a + k]), float(size)))
    return out


def pitch_breaks(y):
    """[(sample, size in semitones)] of the pitch breaks of waveform y (16 kHz), in order"""
    y = np.asarray(y, np.float64); f0, at = pitch(y)
    if not len(f0):
        return []
    loud = loudness(y); found = steps(y, f0, at, loud)
    for x, size in jumps(y, f0, at, loud) + sudden(y, *fine(y), loud):
        if all(abs(x - z) > 480 for z, _ in found):                                                # within 30 ms of another one it is the same break
            found.append((x, size))
    return sorted(found)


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
        t = np.arange(2 * SR) / SR; tone = lambda f: 0.1 * sum(np.sin(2 * np.pi * k * np.cumsum(f) / SR) / k for k in range(1, 16)); smallest = min(r[1] for r in FINE_RULES)
        for base in (110, 200):
            for step in (1.8, 2.8, 4, 5, 7, -1.8, -2.8, -4, -5):                                     # a sudden step: found within 10 ms of where it is
                got = pitch_breaks(tone(np.where(t < 1, base, base * 2 ** (step / 12)))); assert len(got) == (abs(step) > smallest) and all(abs(x - SR) <= 2 * HOP and abs(size - abs(step)) < 0.5 for x, size in got), (base, step, got)
            glide = lambda size, ms: tone(base * 2 ** (size / 12 * np.clip((t - 1) / (ms / 1000), 0, 1))); slower = lambda y: jumps(y, *pitch(y)); finer = lambda y: sudden(y, *fine(y))
            for size, ms in ((4, 10), (-4, 10), (6, 20)):                                          # a jump within one latent frame
                for rule in (slower, finer):
                    got = rule(glide(size, ms)); assert got and len(pitch_breaks(glide(size, ms))) == 1 and all(abs(x - SR) < 0.02 * SR and abs(z - abs(size)) < 0.5 for x, z in got), (base, size, ms, rule, got)
            dip, louder = 1 - 0.7 * np.exp(-((t - 1) / 0.012) ** 2), np.where(t < 1, 0.3, 1)       # speech: glides, a falling tone, consonants
            for y in (glide(5, 40), glide(5, 80), glide(-12, 80), glide(4, 10) * dip, glide(4, 10) * louder):
                assert not slower(y) and not finer(y), (base, slower(y), finer(y))
        y = tone(np.where(t < 1, 110, 110 * 2 ** (7 / 12))); y = np.where(np.abs(t - 1) < 0.002, 0.5 * y.std() * np.random.default_rng(0).standard_normal(len(t)), y)      # the voice is lost for 4 ms
        assert not steps(y, *pitch(y)) and not jumps(y, *pitch(y)) and len(pitch_breaks(y)) == 1, pitch_breaks(y)
        print('ok')
