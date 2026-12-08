"""Measure cross-pause pitch reset (F0 jump across internal silences) in semitones.

Uses a self-contained YIN F0 estimator (NumPy + soundfile, with SciPy resampling
when the input sample rate differs from 16 kHz) so different inference settings
and human reference recordings can be compared with the same ruler.

Default parameters match the numbers reported in issue #8:
  - analysis rate: 16 kHz, 40 ms window (640 samples), 10 ms hop (160 samples)
  - F0 range: 70-400 Hz, YIN CMND threshold 0.15, voiced RMS floor 0.01
  - pause detector: RMS < -35 dB relative to peak for at least 120 ms (12 frames),
    strictly between two non-quiet regions
  - measurement: median voiced F0 in the 150 ms (15 frames) after the pause vs.
    150 ms before the pause (requiring >= 3 voiced frames on each side),
    reported in semitones: 12 * log2(f0_after / f0_before).

Examples:
  python eval/pitch_reset.py path/to/wavs/
  python eval/pitch_reset.py clip1.wav clip2.wav --per-file
  python eval/pitch_reset.py variants/ --ext .mp3 --group-prefix 1
  python eval/pitch_reset.py path/to/wavs/ --json
  python eval/pitch_reset.py --self-test
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Iterable

import numpy as np
import soundfile as sf

SR = 16000
HOP = 160       # 10 ms at 16 kHz
WIN = 640       # 40 ms at 16 kHz
AUDIO_EXTS = ('.wav', '.mp3', '.flac', '.ogg')


def load_audio(path: str | Path, target_sr: int = SR) -> np.ndarray:
    """Read an audio file as mono float32 at ``target_sr`` Hz."""
    y, sr = sf.read(str(path), dtype='float32', always_2d=False)
    if y.ndim > 1:
        y = y.mean(axis=-1, dtype=np.float32)
    if sr != target_sr:
        from scipy.signal import resample_poly
        g = math.gcd(int(sr), int(target_sr))
        y = resample_poly(y, target_sr // g, sr // g).astype(np.float32, copy=False)
    return np.ascontiguousarray(y, dtype=np.float32)


def yin(
    y: np.ndarray,
    sr: int = SR,
    fmin: float = 70.0,
    fmax: float = 400.0,
    th: float = 0.15,
    rms_floor: float = 0.01,
    hop: int = HOP,
    win: int = WIN,
) -> np.ndarray:
    """Estimate frame-level F0 (Hz; NaN for unvoiced frames) via YIN."""
    n = (len(y) - win) // hop
    if n <= 0:
        return np.empty(0, dtype=np.float64)
    f0 = np.full(n, np.nan, dtype=np.float64)
    tmin = max(1, int(sr // fmax))
    tmax = min(win - 1, int(sr // fmin))
    for i in range(n):
        x = y[i * hop : i * hop + win]
        if np.sqrt((x ** 2).mean()) < rms_floor:
            continue
        X = np.fft.rfft(x, 2 * win)
        r = np.fft.irfft(X * np.conj(X))[: tmax + 1]
        e = np.cumsum(x ** 2)
        E0 = e[-1]
        d = np.array(
            [E0 - (e[t - 1] if t else 0.0) + (e[win - 1 - t] if t else E0) for t in range(tmax + 1)],
            dtype=np.float64,
        ) - 2.0 * r
        d[0] = 0.0
        c = np.cumsum(d[1:])
        cmnd = np.ones_like(d)
        cmnd[1:] = d[1:] * np.arange(1, tmax + 1) / np.maximum(c, 1e-9)
        idx = np.where(cmnd[tmin:] < th)[0]
        if len(idx):
            t = tmin + int(idx[0])
            while t + 1 <= tmax and cmnd[t + 1] < cmnd[t]:
                t += 1
            f0[i] = sr / t
    return f0


def rms_db(y: np.ndarray, hop: int = HOP, win: int = WIN) -> np.ndarray:
    """Frame RMS in dB relative to the clip peak frame RMS."""
    n = (len(y) - win) // hop
    if n <= 0:
        return np.empty(0, dtype=np.float64)
    r = np.array(
        [np.sqrt((y[i * hop : i * hop + win] ** 2).mean()) for i in range(n)],
        dtype=np.float64,
    )
    peak = float(r.max())
    if peak <= 0.0:
        return np.full(n, -np.inf, dtype=np.float64)
    return 20.0 * np.log10(r / (peak + 1e-9) + 1e-9)


def fix_octave(f0: np.ndarray) -> np.ndarray:
    """Pull obvious octave-doubling / halving frames back toward the clip median."""
    f = f0.copy()
    valid = ~np.isnan(f)
    if not np.any(valid):
        return f
    m = float(np.median(f[valid]))
    f[valid & (f > 1.7 * m)] /= 2.0
    f[valid & (f < 0.6 * m)] *= 2.0
    return f


def pause_resets(
    f0: np.ndarray,
    quiet: np.ndarray,
    min_gap: int = 12,
    ctx: int = 15,
    min_voiced: int = 3,
    hop: int = HOP,
    sr: int = SR,
) -> list[dict]:
    """Find internal pauses and compute post- vs. pre-pause F0 shift in semitones."""
    f0 = fix_octave(f0)
    voiced_region = ~quiet
    out: list[dict] = []
    i, n = 0, len(f0)
    while i < n:
        if not voiced_region[i]:
            j = i
            while j < n and not voiced_region[j]:
                j += 1
            if j - i >= min_gap and i > 0 and j < n:
                a = f0[max(0, i - ctx) : i]
                b = f0[j : j + ctx]
                a, b = a[~np.isnan(a)], b[~np.isnan(b)]
                if len(a) >= min_voiced and len(b) >= min_voiced:
                    f0_before = float(np.median(a))
                    f0_after = float(np.median(b))
                    st = float(12.0 * np.log2(f0_after / f0_before))
                    out.append(
                        dict(
                            start_s=round(i * hop / sr, 3),
                            end_s=round(j * hop / sr, 3),
                            gap_ms=round((j - i) * hop * 1000.0 / sr, 1),
                            f0_before_hz=round(f0_before, 2),
                            f0_after_hz=round(f0_after, 2),
                            reset_st=st,
                        )
                    )
            i = j
        else:
            i += 1
    return out


def measure_array(
    y: np.ndarray,
    sr: int = SR,
    *,
    fmin: float = 70.0,
    fmax: float = 400.0,
    th: float = 0.15,
    quiet_db: float = -35.0,
    min_gap_ms: float = 120.0,
    ctx_ms: float = 150.0,
    min_voiced: int = 3,
) -> list[dict]:
    """Measure internal-pause pitch resets on a mono float waveform."""
    y = np.asarray(y, dtype=np.float32)
    if y.ndim > 1:
        y = y.mean(axis=-1, dtype=np.float32)
    if sr != SR:
        from scipy.signal import resample_poly
        g = math.gcd(int(sr), SR)
        y = resample_poly(y, SR // g, sr // g).astype(np.float32, copy=False)
    f0 = yin(y, sr=SR, fmin=fmin, fmax=fmax, th=th)
    if not len(f0):
        return []
    q = rms_db(y)[: len(f0)] < quiet_db
    min_gap = max(1, int(round(min_gap_ms / (HOP * 1000.0 / SR))))
    ctx = max(1, int(round(ctx_ms / (HOP * 1000.0 / SR))))
    return pause_resets(f0, q, min_gap=min_gap, ctx=ctx, min_voiced=min_voiced)


def measure_file(path: str | Path, **kwargs) -> list[dict]:
    """Load an audio file and measure its internal-pause pitch resets."""
    y = load_audio(path, target_sr=SR)
    return measure_array(y, sr=SR, **kwargs)


def summarize(resets: Iterable[float], n_files: int | None = None) -> dict:
    """Aggregate signed semitone resets into summary statistics."""
    arr = np.asarray(list(resets), dtype=np.float64)
    out = dict(pauses=int(len(arr)))
    if n_files is not None:
        out['files'] = int(n_files)
    if len(arr) == 0:
        out.update(
            mean_abs_st=None,
            median_abs_st=None,
            p90_abs_st=None,
            mean_up_jump_st=None,
            signed_mean_st=None,
            max_abs_st=None,
        )
        return out
    abs_arr = np.abs(arr)
    out.update(
        mean_abs_st=round(float(abs_arr.mean()), 4),
        median_abs_st=round(float(np.median(abs_arr)), 4),
        p90_abs_st=round(float(np.percentile(abs_arr, 90)), 4),
        mean_up_jump_st=round(float(np.clip(arr, 0.0, None).mean()), 4),
        signed_mean_st=round(float(arr.mean()), 4),
        max_abs_st=round(float(abs_arr.max()), 4),
    )
    return out


def collect_files(paths: list[str], exts: tuple[str, ...] = AUDIO_EXTS, recursive: bool = False) -> list[Path]:
    """Expand file and directory arguments into a sorted list of audio files."""
    exts_low = tuple(e.lower() if e.startswith('.') else '.' + e.lower() for e in exts)
    found: list[Path] = []
    for raw in paths:
        p = Path(raw)
        if p.is_file():
            found.append(p)
        elif p.is_dir():
            it = p.rglob('*') if recursive else p.iterdir()
            found.extend(sorted(x for x in it if x.is_file() and x.suffix.lower() in exts_low))
        else:
            raise FileNotFoundError(f'path not found: {raw}')
    return found


def _format_summary(label: str, stats: dict) -> str:
    if stats['pauses'] == 0:
        return f'{label}  pauses 0  (no qualifying internal pauses)'
    return (
        f"{label}  pauses {stats['pauses']}  "
        f"mean|reset| {stats['mean_abs_st']:.2f} st  "
        f"median {stats['median_abs_st']:.2f} st  "
        f"mean up-jump {stats['mean_up_jump_st']:.2f} st  "
        f"max {stats['max_abs_st']:.1f} st"
    )


def _self_test() -> None:
    """Verify YIN + pause detector accuracy on synthetic tones and edge cases."""
    def tone(freq: float, sec: float, sr: int) -> np.ndarray:
        t = np.arange(int(round(sec * sr)), dtype=np.float64) / sr
        return (0.5 * np.sin(2.0 * math.pi * freq * t)).astype(np.float32)

    # +4.00 st upward jump (200 -> 251.98 Hz) and -5.00 st downward jump (251.98 -> 188.77 Hz)
    f1, f2, f3 = 200.0, 200.0 * (2.0 ** (4.0 / 12.0)), 200.0 * (2.0 ** (-1.0 / 12.0))
    for sr in (16000, 48000):
        sil = np.zeros(int(0.25 * sr), dtype=np.float32)
        y = np.concatenate([tone(f1, 0.4, sr), sil, tone(f2, 0.4, sr), sil, tone(f3, 0.4, sr)])
        r = measure_array(y, sr=sr)
        assert len(r) == 2, f'sr={sr}: expected 2 pauses, got {len(r)}'
        # Integer-lag YIN at 16 kHz has ~0.27 st quantization step near 250 Hz
        assert abs(r[0]['reset_st'] - 4.0) < 0.30, f'sr={sr}: up jump {r[0]}'
        assert abs(r[1]['reset_st'] - (-5.0)) < 0.30, f'sr={sr}: down jump {r[1]}'

    # Silence and very short input should not raise or emit warnings
    assert measure_array(np.zeros(16000, dtype=np.float32)) == []
    assert measure_array(np.zeros(100, dtype=np.float32)) == []
    assert summarize([])['pauses'] == 0
    print('self-test OK (16 kHz & 48 kHz synthetic jumps, silence, short clips)')


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description='Measure cross-pause F0 pitch reset (semitones) across audio clips.')
    ap.add_argument('paths', nargs='*', help='Audio files or directories to evaluate')
    ap.add_argument('--ext', nargs='+', default=list(AUDIO_EXTS), help='Extensions to include when scanning directories')
    ap.add_argument('--recursive', action='store_true', help='Recurse into subdirectories')
    ap.add_argument('--group-prefix', type=int, default=0, help='Group files by the first N characters of their basename (0 = single group)')
    ap.add_argument('--per-file', action='store_true', help='Print per-file pause reset details')
    ap.add_argument('--json', action='store_true', dest='as_json', help='Emit machine-readable JSON')
    ap.add_argument('--fmin', type=float, default=70.0, help='Minimum F0 in Hz (default: 70)')
    ap.add_argument('--fmax', type=float, default=400.0, help='Maximum F0 in Hz (default: 400)')
    ap.add_argument('--yin-th', type=float, default=0.15, help='YIN CMND threshold (default: 0.15)')
    ap.add_argument('--quiet-db', type=float, default=-35.0, help='Quiet threshold in dB below clip peak (default: -35)')
    ap.add_argument('--min-gap-ms', type=float, default=120.0, help='Minimum internal pause length in ms (default: 120)')
    ap.add_argument('--ctx-ms', type=float, default=150.0, help='Pre/post-pause F0 window in ms (default: 150)')
    ap.add_argument('--min-voiced', type=int, default=3, help='Minimum voiced frames required on each side (default: 3)')
    ap.add_argument('--self-test', action='store_true', help='Run built-in synthetic verification and exit')
    args = ap.parse_args(argv)

    if args.self_test:
        _self_test()
        return 0
    if not args.paths:
        ap.error('provide at least one audio file or directory (or --self-test)')

    files = collect_files(args.paths, exts=tuple(args.ext), recursive=args.recursive)
    if not files:
        ap.error('no matching audio files found')

    params = dict(
        fmin=args.fmin,
        fmax=args.fmax,
        th=args.yin_th,
        quiet_db=args.quiet_db,
        min_gap_ms=args.min_gap_ms,
        ctx_ms=args.ctx_ms,
        min_voiced=args.min_voiced,
    )

    groups: dict[str, list[float]] = {}
    group_files: dict[str, int] = {}
    per_file: list[dict] = []

    for f in files:
        events = measure_file(f, **params)
        vals = [e['reset_st'] for e in events]
        key = f.name[: args.group_prefix] if args.group_prefix > 0 else 'all'
        groups.setdefault(key, []).extend(vals)
        group_files[key] = group_files.get(key, 0) + 1
        if args.per_file or args.as_json:
            per_file.append(dict(file=str(f), group=key, **summarize(vals), events=events))

    summary = {k: summarize(v, n_files=group_files[k]) for k, v in groups.items()}

    if args.as_json:
        payload = dict(params=params, groups=summary)
        if args.per_file:
            payload['files'] = per_file
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0

    if args.per_file:
        for item in per_file:
            st_list = ', '.join(f"{e['reset_st']:+.2f}st@{e['start_s']:.2f}s" for e in item['events']) or 'none'
            print(f"{item['file']}: {item['pauses']} pauses [{st_list}]")
        print()

    for k, st in summary.items():
        print(_format_summary(k, st))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
