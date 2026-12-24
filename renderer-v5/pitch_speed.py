"""Small voice cracks: inside a vowel the pitch jumps and stays at the new place.  The jump is turned into a glide in the waveform.

The renderer works in latent frames of 20 ms and has no pitch input.  Now and then the voice moves by 3 to 6 semitones within 20 ms.
A person needs at least 124 ms for 4 semitones (Xu and Sun, 2002, "Maximum speed of pitch change and how it may relate to speech").
pitch_break.py finds the jumps from one 5 ms frame to the next and has their noise drawn again.  What is left after that is handled
here without the model.

limit(y) follows the glottal cycles of every loud voiced stretch and reads the pitch of each cycle.  A crack is a place where
  - the pitch moves by more than CRACK semitones within 20 ms,
  - this is most of a move that lasts: 5 to 40 ms later the voice is more than CRACK semitones from where it was 5 to 40 ms before,
  - and the level goes on as before.
The rest is left alone, because the pitch of people moves as fast in a falling tone, next to a consonant, or for a single odd cycle.
Around a crack the new contour is the mean of the lowest contour above the old one and the highest contour below it that move by at most
`speed` semitones per second: a jump of h semitones turns into a glide of 2 h / speed seconds around the same place.  There the cycles are
laid out again at the new distances, and each copy fades into the next in the middle of the cycle (PSOLA).  Every changed stretch begins
and ends on a cycle of the original, so the duration stays the same, and so does every sample outside of these stretches.

Two wider rules were tried first.  Slowing down every glide above 100 semitones per second lowered the UTMOS score of 100 Mandarin
sentences by 0.015 (95 % interval 0.006 to 0.024), and every move of more than 3 semitones within 20 ms by 0.009 (0.003 to 0.016).
With both of them a recognizer got the word "backup" wrong in one sentence: the pitch moves at both ends of its short second vowel.

NumPy only, about 20 ms per second of audio on one CPU thread."""
import numpy as np

from pitch_break import HOP, SR, level, pitch

SPEED, FREE = 100.0, 1000.0                            # semitones per second allowed around a crack and elsewhere
CRACK, WITHIN = 3.0, 0.021                             # a crack: the pitch moves by more than CRACK semitones within WITHIN seconds,
SUDDEN = 0.7                                           # of a move that lasts, at least this part happens within WITHIN seconds
DIP, RISE = 3.0, 6.0                                   # while the vowel goes on: at most so many dB of a dip there, and of a difference between before and after
BELOW, ALIKE = 18.0, 0.6                               # what is left alone: cycles this many dB under the loud parts, or, two or more in a row, less similar to the next one
EDGE, STEP = 0.015, 7.0                                # seconds at both ends of a voiced stretch; a larger step (octave, creak) divides a stretch
LEAST, SAME = 0.4, 0.15                                # semitones: a stretch is only touched for a change of at least LEAST, and up to where it falls below SAME
PAST, AHEAD, LONGEST = 4800, 1920, 4800                # samples, Stream: context before a block, audio needed after a sample to settle it, the most that is held back
TAPS, FADE = 32, 0.4                                   # half the length of the interpolation filter; the part of a cycle, in the middle between two marks, where one copy fades into the next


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


def cracks(y, t, s, crack):
    """contour s (semitones) at the times t (seconds) -> how far the pitch moves within 20 ms around every cycle, 0 where that is no crack"""
    far = np.where(np.abs(t[:, None] - t[None]) < WITHIN, np.abs(s[:, None] - s[None]), 0); most = far.max(1); most[most <= crack] = 0; fast = np.zeros(len(t), int)
    for i, j in zip(*np.nonzero(np.triu(far > crack))):
        fast[i + 1:j + 1] = 1                                                  # fast[g]: the pitch moves fast between the cycles g - 1 and g
    edge = np.flatnonzero(np.diff(np.r_[0, fast, 0]))
    for a, b in zip(edge[0::2], edge[1::2]):
        k = a + int(np.abs(np.diff(s[a - 1:b])).argmax()); x = (t[k - 1] + t[k]) / 2      # here the pitch moves most
        before, after = s[(t > x - 0.04) & (t < x - 0.005)], s[(t > x + 0.005) & (t < x + 0.04)]
        now = level(y, np.clip(int(x * SR) + np.arange(-640, 641, 40), 0, len(y) - 1)); left, there, right = now[:11].max(), now[8:25].min(), now[22:].max()      # -40 .. -15, -20 .. 20, 15 .. 40 ms
        whole = abs(np.median(after) - np.median(before)) if min(len(before), len(after)) > 1 else 0
        if whole <= crack or most[a - 1:b].max() < SUDDEN * whole or min(left, right) - there > DIP or abs(right - left) > RISE:
            most[a - 1:b] = 0
    return most


def slow(t, s, most, speed):
    """contour s (semitones) at the times t (seconds) -> the same, but around every crack it moves by at most `speed` semitones per second"""
    there = most > 0; around = (np.abs(t[:, None] - t[None])[:, there] < most[there] / speed + 0.01).any(1)
    way = np.where(around, speed, FREE); way = np.r_[0, np.cumsum((way[1:] + way[:-1]) / 2 * np.diff(t))]; d = np.abs(way[:, None] - way[None])
    return 0.5 * ((s[None] + d).min(1) + (s[None] - d).max(1))


def moved(y, a, n, shift):
    """y[a + shift : a + shift + n] for a shift in fractions of a sample (windowed sinc)"""
    i = int(np.floor(shift)); f = shift - i; a = a + i
    if f < 1e-6:
        return y[a:a + n]
    t = np.arange(1 - TAPS, TAPS + 1) - f; h = np.sinc(t) * (0.5 + 0.5 * np.cos(np.pi * t / TAPS)) * (np.abs(t) < TAPS)
    lo, hi = a - TAPS + 1, a + n + TAPS; x = np.pad(y[max(0, lo):hi], (max(0, -lo), max(0, hi - len(y))))
    return np.convolve(x, h[::-1] / h.sum(), 'valid')


def lay(y, out, marks, t, goal, first, last):
    """write the cycles between two of the marks into `out` at the pitch goal(t)"""
    a, b = marks[first], marks[last]; x = np.linspace(a, b, max(int((b - a) / 8), 16)); f = SR * 2 ** (np.interp(x / SR, t, goal) / 12)
    area = lambda z: float(np.sum((z[1:] + z[:-1]) / 2 * np.diff(x))) / SR
    n = max(1, int(round(area(f)))); bump = np.sin(np.pi * (x - a) / (b - a)) ** 2; f = f + bump * (n - area(f)) / area(bump)      # a whole number of cycles
    phase = np.r_[0, np.cumsum((f[1:] + f[:-1]) / 2 * np.diff(x)) / SR]; new = np.interp(np.arange(n + 1), phase, x); new[0], new[-1] = a, b
    old = marks[np.abs(marks[None] - new[:, None]).argmin(1)]                  # every new cycle sounds like the original one closest to it
    for k in range(n):
        p, q = int(np.ceil(new[k])), int(np.ceil(new[k + 1]))
        if q > p:
            fade = 0.5 - 0.5 * np.cos(np.pi * np.clip(((np.arange(p, q) - new[k]) / (new[k + 1] - new[k]) - 0.5) / FADE + 0.5, 0, 1))
            out[p:q] = (1 - fade) * moved(y, p, q - p, old[k] - new[k]) + fade * moved(y, p, q - p, old[k + 1] - new[k + 1])


def limit(y, speed=SPEED, start=0, loud=None, crack=CRACK):
    """waveform (16 kHz) -> (the same with its cracks slowed down to `speed`, [(first sample, last sample, semitones)] of the changed stretches).
    Nothing before sample `start` is changed.  loud: the level (dB) of the loud parts, measured on y if None"""
    y = np.asarray(y); kind = y.dtype; y = y.astype(np.float64); out = y.copy(); f0, at = pitch(y); changed = []
    if not len(f0):
        return out.astype(kind), changed
    now = level(y, at); least = (np.percentile(level(y), 95) if loud is None else loud) - BELOW; edge = np.flatnonzero(np.diff(np.r_[0, (f0 > 0).astype(int), 0]))
    for a, b in zip(edge[0::2], edge[1::2] - 1):                               # a voiced stretch
        track = 12 * np.log2(f0[a:b + 1])
        if b - a < 12 or at[b] < start or np.abs(track[4:] - track[:-4]).max() < 0.8 * speed * 4 * HOP / SR:
            continue                                                           # short, or nothing fast in it
        marks, alike = cycles(y, f0, at, a, b, a + int(now[a:b + 1].argmax()))
        if len(marks) < 10:
            continue
        t, s = (marks[1:] + marks[:-1]) / 2 / SR, 12 * np.log2(1 / np.diff(marks))
        same = alike > ALIKE; same[1:-1] |= same[:-2] & same[2:]               # a single odd cycle may be the crack itself
        good = (t > marks[0] / SR + EDGE) & (t < marks[-1] / SR - EDGE) & same & (np.interp(t * SR, at, now) > least) & (marks[:-1] > start - 1)
        ends = np.flatnonzero(np.diff(np.r_[0, good.astype(int), 0]))
        for i, j in zip(ends[0::2], ends[1::2]):
            cuts = [k for k in range(i + 3, j - 2) if abs(np.median(s[k:k + 3]) - np.median(s[k - 3:k])) > STEP]
            for p, q in zip([i] + [k + 2 for k in cuts], [k - 2 for k in cuts] + [j]):
                if q - p < 8:
                    continue
                c, tc = s[p:q], t[p:q]; even = c.copy(); even[1:-1] = np.median(np.stack([c[:-2], c[1:-1], c[2:]]), 0); most = cracks(y, tc, even, crack)
                if not most.any():
                    continue
                goal = slow(tc, even, most, speed)
                if p and marks[p - 1] <= start - 1:                            # the cycle before was sent: go on from its pitch
                    goal = np.clip(goal, even[0] - speed * (tc - tc[0]), even[0] + speed * (tc - tc[0]))
                far = np.convolve(np.abs(goal - even) > SAME, np.ones(5), 'same') > 0; here = np.flatnonzero(np.diff(np.r_[0, far.astype(int), 0]))
                for u, v in zip(here[0::2], here[1::2]):
                    size = np.abs(goal - even)[u:v].max()
                    if LEAST <= size <= STEP / 2:
                        lay(y, out, marks[p:q + 1], tc, goal, u, v); changed.append((int(np.ceil(marks[p + u])), int(np.ceil(marks[p + v])), round(float(size), 1)))
    return out.astype(kind), changed


class Stream:
    """limit() for audio that arrives in blocks.

    A changed stretch leaves in one piece, and a sample leaves only when the AHEAD samples after it are known or were announced.
    With them announced a block leaves as it came, unless a changed stretch reaches over its end: that stretch goes with the next block."""

    def __init__(self, speed=SPEED):
        self.speed = speed
        self.past = np.zeros(0, np.float32)                                    # the original of what was sent, the last PAST samples
        self.held = np.zeros(0, np.float32)                                    # received and not sent yet
        self.levels = np.zeros(0)                                              # of everything sent, every 5 ms: tells the loud parts from the rest

    def push(self, y, ahead=(), last=False):
        """take the next samples, and those that will probably follow -> (the samples that can be sent now, the changed stretches in them)"""
        new = np.concatenate([self.held, np.asarray(y, np.float32)]); ahead = np.zeros(0, np.float32) if last else np.asarray(ahead, np.float32); n = len(self.past)
        now = level(new) if len(new) else np.zeros(0); every = np.concatenate([self.levels, now])
        y = np.concatenate([self.past, new, ahead]); out, changed = limit(y, self.speed, n, np.percentile(every, 95) if len(every) else None)
        end = n + len(new) if last else max(n, n + len(new) - max(0, AHEAD - len(ahead)))
        over = [a for a, b, _ in changed if a < end < b]                       # the stretch that reaches over the end waits
        if over:
            end = max(over[0], n + len(new) - LONGEST); out[over[0]:] = y[over[0]:]      # but not for ever
        self.levels = np.concatenate([self.levels, now[:(end - n) // HOP]]); self.held = new[end - n:]; self.past = np.concatenate([self.past, new[:end - n]])[-PAST:]
        return out[n:end], [(a - n, b - n, size) for a, b, size in changed if n <= a and b <= end]


if __name__ == '__main__':          # python pitch_speed.py in.wav out.wav; without files, a self-test on synthetic tones
    import sys
    if sys.argv[1:]:
        import soundfile as sf
        import soxr
        y, sr = sf.read(sys.argv[1], always_2d=True); y, changed = limit(soxr.resample(y.mean(1), sr, SR)); sf.write(sys.argv[2], y, SR)
        print([f'{a / SR:.2f}-{b / SR:.2f} s: {size} semitones' for a, b, size in changed])
    else:
        t = np.arange(2 * SR) / SR; tone = lambda f: (0.1 * sum(np.sin(2 * np.pi * k * np.cumsum(f) / SR) / k for k in range(1, 16))).astype(np.float32)
        fastest = lambda y: np.abs((lambda s: s[4:] - s[:-4])(12 * np.log2(pitch(y)[0][10:-10]))).max() / (4 * HOP / SR)
        def stream(y, block, ahead):                                           # in blocks, `ahead` samples of what follows announced
            s, parts = Stream(), []
            for a in range(0, len(y), block):
                parts.append(s.push(y[a:a + block], y[a + block:a + block + ahead], a + block >= len(y))[0]); assert len(s.held) <= LONGEST + AHEAD
            return np.concatenate(parts)
        for base in (110, 200, 320):
            for size in (4, 6, -4):
                for ms in (0, 10):                                             # a crack: slowed down around the same place, everything else untouched
                    y = tone(base * 2 ** (size / 12 * np.clip((t - 1) / (ms / 1000 + 1e-6), 0, 1))); z, changed = limit(y); (a, b, _), = changed
                    assert len(z) == len(y) and abs((a + b) / 2 - SR) < 0.03 * SR and np.array_equal(z[:a], y[:a]) and np.array_equal(z[b:], y[b:]), (base, size, ms, changed)
                    for w in (z, stream(y, 3200, 1920), stream(y, 3200, 0), stream(y, 640, 0)):
                        assert len(w) == len(y) and fastest(w) < 1.05 * SPEED < fastest(y), (base, size, ms, fastest(y), fastest(w))
            step = lambda size, ms: tone(base * 2 ** (size / 12 * np.clip((t - 1) / (ms / 1000 + 1e-6), 0, 1)))
            dip = 1 - 0.7 * np.exp(-((t - 1) / 0.012) ** 2); blip = tone(base * 2 ** (4 / 12 * ((t > 1) & (t < 1.015))))
            for y in (step(6, 60), step(-12, 80), step(2.5, 0), step(4, 0) * dip, step(4, 0) * np.where(t < 1, 0.3, 1), blip):      # speech: glides, a falling tone, a small step, consonants, one odd cycle
                assert not limit(y)[1], (base, limit(y)[1])
        y = tone(200 * 2 ** (np.sign(np.sin(2 * np.pi * 8 * t)) / 6))          # a crack every 62 ms: nothing waits longer than LONGEST
        assert fastest(limit(y)[0]) < 0.8 * fastest(y) and len(stream(y, 1280, 1920)) == len(y)
        print('ok')
