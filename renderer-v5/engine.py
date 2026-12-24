"""Real inference engine: text (+ optional voice description, + optional reference audio) -> 16 kHz speech, with timing,
emphasis and pronunciation control for dubbing.

    Engine(...).synth(text, description=None, reference=None, seed=0, duration=None, fit='auto') -> (float32 waveform at 16 kHz, info)

Pipeline per chunk:
    control.parse (markup) -> frontend.py in the MFA environment (phones bound to Barbet tokens; pronunciation overrides)
    -> Barbet states of the prompt -> timing model (natural durations, pauses) -> control.plan_chunk (emphasis, pauses,
    exact spans, exact total) -> renderer (Euler, full-condition guidance) -> semantic-VAE decoder
Long text is cut at sentence punctuation into chunks of at most `max_chars` characters (the models were trained on windows up to 20 s).

Timing (see control.py for the markup):  `duration` = length of the whole output in seconds (exact to the sample);
cues {@3.2s} / {@3.2-5.0s} place speech on the time line; [..]{1.5s} fixes a span; {0.5s} is an exact pause.
`fit` decides what happens inside a window:  'fill' the speech is stretched or compressed to take the whole window,
'max' it is only compressed when it would not fit,  'auto' (default) = fill when that changes the natural length by less
than 25 %, otherwise natural speed followed by silence; a window that is too short is always compressed.
Durations are planned in 10 ms ticks and rendered in 20 ms frames, so cue starts are exact and span lengths exact to 10 ms.

Voice: every chunk is conditioned on one CAM++ speaker embedding --
    reference audio given      -> its embedding (voice cloning)
    `voice` given              -> that embedding (a voice saved from an earlier call: info['voice'])
    otherwise, `no_reference` =
        'anchor' (default)     -> the first chunk is rendered once without an embedding, the CAM++ embedding of that audio
                                  becomes the voice and every chunk is rendered with it (stable, cleanest)
        'prior'                -> an embedding sampled from the voice prior (voice_prior.py; varied voices, reproducible by seed)
        'none'                 -> no embedding at all (the renderer's averaged voice; can drift)

Emphasis [字]{重}: the syllable is lengthened (control.EMPH_SCALE) and, with a renderer trained for it (train_v4c.py: the
checkpoint's args have `t1`), marked as prominent through the score encoder's stress input."""
import json, numbers, os, re, subprocess, sys, zlib
from dataclasses import replace
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / 'renderer-v4'))
from model_v4 import V2_INIT, build_system_v4, conditions_v2, load_semvae, sample  # noqa: E402,F401
from model_v2 import guidance_at, parse_guidance  # noqa: E402,F401
from common import G, RELEASE  # noqa: E402
from spk import CamPlus  # noqa: E402
from timing import SIL, sequence  # noqa: E402
sys.path.insert(0, str(HERE.parent / 'renderer-v6'))
from timing_v7 import TimingModel7, load_tempo, load_timing, mu_table, stats as tempo_stats, vocabulary_of  # noqa: E402
from english_stress import StressLexicon, base as unstressed  # noqa: E402
from english_g2p import Reader  # noqa: E402
from gen_v5 import controls  # noqa: E402
from control import MarkupError as Unsupported, parse, plan_chunk, split_spans  # noqa: E402
from prosody import phone_stats, syllabify, vowel_set  # noqa: E402
from model_v4d import enable_known  # noqa: E402
import fast_flow  # noqa: E402
import small  # noqa: E402
import pitch_speed as pitch_glide  # noqa: E402
from pitch_break import pitch_breaks, severity  # noqa: E402

RUNS = G / 'renderer-v5/runs'                       # weights are assets (common.G), code is wherever this file is
RENDERER = G / 'renderer.safetensors'                 # the renderer (renderer_config.json beside it)
TIMING = G / 'timing_speech.pt'   # timing-v8 continued with the Taiwanese phone rows (vocabulary v8): one timing model for the three languages; before: timing-v8/step-020000.pt
PRIOR = G / 'voice_prior.pt'
T2U = None                                   # the earlier unit path of Taiwanese (not part of this release)
STEPS = 8                                                    # Euler steps of the flow.  One listener, 2026-11-17: without a recording condition 4 steps beat 16 (ab7, 9 of 11: more
                                                             # steps bring the flaws of the training audio with the detail); with the clean condition 16 beat 4 (ab9 5 / 1 / 2,
                                                             # ab10 2 / 4 / 0), 8 = 16 (1 / 5 / 1) and 32 adds nothing (1 / 5 / 0)
CFG = 2.5                                                    # guidance of the flow: a number, or a schedule over the Euler steps
                                                             # (model_v2.guidance_at: 'linear:2.5:1.1', 'interval:2.5:0.25:0.75')
TAIL_GUIDANCE = (1.0, 0.2)                                   # (scale, seconds): flow guidance on the phrase tails, i.e. the last `seconds` of speech
                                                             # before every pause of at least TAIL_PAUSE and before the end of a chunk, plus the
                                                             # first TAIL_AFTER of that pause; the rest keeps cfg.  None = cfg everywhere (the default
                                                             # before 2026-12-08).  At cfg 2.5 the tails come out more periodic than read speech (issue #8)
                                                             # The self-anchoring pass keeps cfg everywhere, so a seed keeps its voice and timing
TAIL_GUIDANCE_NAN = None                                     # TAIL_GUIDANCE for Taiwanese ([台語] text): off.  A phrase-final syllable keeps its citation tone, and
                                                             # the tails changed the final F0 slope of 4 of 33 phrase ends (2026-12-08; Mandarin 0 of 7)
TAIL_PAUSE, TAIL_AFTER, TAIL_RAMP = 12, 0.1, 4               # ticks (10 ms), seconds, ticks of linear ramp at both edges of a tail
END_PAUSE = 0.3                                              # seconds: the least silence after the last phone of a chunk with natural timing.  The timing
                                                             # model plans at most 30 ticks there and often less (2026-12-08: 6-31 ticks on 12 sentences x
                                                             # 2 seeds at rate 1.0; 4-5 on two lines with another voice at rate 1.2, where lock_tempo also
                                                             # divides it by the rate).  The renderer puts the release of the last syllable into that
                                                             # silence; when it is short, the chunk stops while the vowel still sounds (those two lines:
                                                             # last 40 ms at -23 dB re peak, median of 16 renders; with 0.3 s and END_FADE -58 dB, and 1
                                                             # of the 16 got an extra short syllable at the end; the 12 sentences: CER the same, 1.79%).
                                                             # Not applied when the chunk has to fill a time window (duration= or a cue), nor
                                                             # where the text sets that pause itself ('...。{0.5s}').  None = the plan as it is, as before
END_PAUSE_NAN = None                                         # END_PAUSE for Taiwanese ([台語] text): off, the plan as it is
END_FADE, END_RELEASE = 0.1, 0.2                             # seconds: wherever END_PAUSE applies, the last END_FADE of the chunk fades to zero (raised
                                                             # cosine), never closer than END_RELEASE to the last phone.  A silence longer than the one the
                                                             # renderer planned reads to it as a gap before more speech: it sometimes starts a sound at the
                                                             # very end (2026-12-08: 5 of 11 lengthened ends rose 8-16 dB in their last 50 ms, the loudest
                                                             # to -34 dB re peak).  At rate 1.0 the release is below -30 dB by the end of the last phone
                                                             # (median of 24 renders, at most 40 ms after it); at rate 1.2 it ran on up to 0.18 s (the two
                                                             # lines above), and the fade met at most -33 dB of it
READ_AS = {'唸': '念'}                                       # characters the Mandarin front end reads wrongly, shown to it (and to the LM) as another
                                                             # character of the same length: its dictionary has 唸 only as diàn, Taiwan Mandarin says
                                                             # niàn (唸書, 唸出來).  A reading given in the markup still wins ([唸]{dian4})
EN_STRESS = 'timing'                                         # where the primary stress of English words (english_stress, the 'en_AA1' symbols) goes: 'timing' = the
                                                             # timing model only, the renderer gets the unstressed symbol; 'both' = timing model and renderer (before
                                                             # 2026-12-20).  With the stressed symbol the renderer raised the pitch of stressed English vowels far
                                                             # above the voice (Hotline: 366 Hz on a voice at about 220 Hz), heard as a voice crack.  Vowels more than
                                                             # 6 semitones above the median pitch of their sentence, 20 sentences x 2 seeds: English 14.5 % with
                                                             # 'both', 8.2 % with 'timing' (Mandarin 6.3 %); English words a recognizer found 46 / 60 and 45 / 60.
                                                             # No stress at all: 6.2 %, but 44 / 60 (Hotline, Production misread).  Engine(en_stress='both') = before
PITCH_RETRIES = 3                                            # how often the noise around a pitch break is drawn again (pitch_break.py: the voice jumps by more than 3 semitones
                                                             # in the middle of a loud vowel, heard as a voice crack).  The chunk is rendered, checked, and where it breaks only
                                                             # the noise from PITCH_BEFORE to PITCH_AFTER the break is new; the rendering whose breaks add up to the least is kept.
                                                             # 0 = not checked, as before 2026-12-24.  The self-anchoring pass is not checked, so a seed keeps its voice
PITCH_BEFORE, PITCH_AFTER = 10, 5                            # latent frames (20 ms)
PITCH_SPEED = pitch_glide.SPEED                              # semitones per second: where the pitch jumps by more than 3 semitones within 20 ms inside a vowel and stays there, the
                                                             # jump becomes a glide of at most this speed, in the waveform (pitch_speed.py).  PITCH_RETRIES only sees jumps from one
                                                             # 5 ms frame to the next.  0 = left as rendered.  Not applied to the self-anchoring pass either
PITCH_CONTEXT, PITCH_AHEAD = 8000, 4                         # the check of a streamed block hears this many samples that were sent before it, and this many latent frames of the next
                                                             # block: a break is only certain when the vowel goes on for 30 ms after it
REC = 'pristine'                                             # recording condition when the caller gives none (rec_presets.json): 'studio' beat unspecified at 16 steps (ab9 7 / 0 / 0),
                                                             # 'pristine' beat 'studio' (ab10 5 / 2 / 0).  Engine(rec=None) = unspecified
NAN_TAG = '[台語]'
NAN_LATIN = re.compile(r"[A-Za-z][A-Za-z0-9'’\-]*(?:[ \-]+[A-Za-z][A-Za-z0-9'’\-]*)*")      # a run of English words inside Taiwanese text
TL2U = None
TL_MARK = re.compile(r'\]\{[^{}]*(?:台羅|臺羅|台|臺|tl)[:：]')
NAN_GUIDANCE = 2.0                                            # text guidance of the text -> units model: needs a model trained with --p-uncond (t2u-b / t2u-c)
TEMPO_CAL = 0.075                                   # log units added to every phone duration of a v7 plan, see Engine.lock_tempo
TEMPO = G / 'tempo_estimator.pt'       # reference audio -> tempo of its speaker (timing_v7.TempoEstimator), used by a v7 timing model
PRIOR_GUIDANCE, PRIOR_TEMPERATURE = 2.0, 0.6        # chosen on the tuning panel (evals/tuning-s750-prior-g2t06)
SPOKEN = re.compile(r'[一-鿿]')
TW_ONLY = set('毋袂佇咧矣閣攏啥遮遐佮欲予阮恁逐蹛个濟媠𪜶𣍐囡')      # characters that only written Taiwanese uses: such a sentence is not translated
TL_HAN = re.compile(r'[㐀-鿿\U00020000-\U0003ffff]')      # the characters nan/tl_front.py reads
EN_VOWELS = {'AA', 'AE', 'AH', 'AO', 'AW', 'AY', 'EH', 'ER', 'EY', 'IH', 'IY', 'OW', 'OY', 'UH', 'UW'}
PUNCT = re.compile(r'[，、,：:；;。！？!?]')
PUNCT_PAUSE = {'、': 23, '，': 26, ',': 26}; PUNCT_STOP = 36   # Engine(pauses='punct'): ticks of a pause the timing model did not plan, by the last
                                                             # punctuation mark there (medians of its own pauses on eval/); PUNCT_STOP: any other mark
PREFIX_FRAMES = 150                                 # acoustic prefix given to the next chunk (3 s; the flow sees 3.9 s back)
DEC_PAD = 3
DEC_CONTEXT, DEC_LOOKAHEAD = 80, 2                 # decoder: 66 latent frames of receptive field (80 used), 2 frames of iSTFT look-ahead


def parse_tail(text):
    """'1.0:0.2' -> (1.0, 0.2), 'off' -> None: TAIL_GUIDANCE from the command line"""
    if str(text).strip().lower() in ('off', 'none'):
        return None
    scale, seconds = (float(x) for x in str(text).split(':'))
    return scale, seconds


def end_fade_ticks(end, tail, total, own):
    """ticks to fade at the end of a chunk (END_FADE): end = its last pause in ticks, tail = the END_PAUSE ticks used (None = off),
    total = its time window, own = the text set that pause itself.  Wherever END_PAUSE applies, never within END_RELEASE of the last phone."""
    if tail is None or total is not None or own:
        return 0
    return int(min(round(END_FADE * 100), max(0, int(end) - round(END_RELEASE * 100))))


def fade_end(y, start, end, n):
    """samples start .. start + len(y) of a chunk that is `end` samples long, its last n samples ramped down to zero (raised cosine);
    applying it block by block gives the same samples as applying it once to the whole chunk"""
    a, b = max(start, end - n), min(start + len(y), end)
    if n <= 0 or a >= b:
        return y
    k = np.arange(a, b) - (end - n); y = np.array(y, copy=True)
    y[a - start:b - start] *= (0.5 + 0.5 * np.cos(np.pi * (k + 1) / n)).astype(y.dtype)
    return y


def tail_weights(units, frames, seconds, after=TAIL_AFTER, ramp=TAIL_RAMP, min_pause=TAIL_PAUSE):
    """units = [(symbol, ticks, ...)] of a chunk -> float32 [frames] (20 ms latent frames): 1 on the last `seconds` of speech
    before a phrase end (a pause of at least `min_pause` ticks, the pause that ends the chunk, or the end itself) and on the
    first `after` seconds of that pause, 0 elsewhere, with linear ramps of `ramp` ticks"""
    lens = np.array([int(u[1]) for u in units]); sil = [u[0] == SIL for u in units]; ends = np.cumsum(lens)
    m = np.zeros(int(lens.sum()), np.float32); n = len(units)
    for i in range(n):
        if sil[i] or (i + 1 < n and not sil[i + 1]):
            continue                                            # not the last unit of a stretch of speech
        if i + 1 >= n - 1 or lens[i + 1] >= min_pause:
            e = int(ends[i]); m[max(0, e - round(seconds * 100)):e + round(after * 100)] = 1
    if ramp > 1:
        m = np.convolve(np.pad(m, ramp, mode='edge'), np.ones(ramp, np.float32) / ramp, 'same')[ramp:-ramp]      # edge: a chunk that ends in a tail stays at 1
    m = np.pad(m, (0, max(0, 2 * frames - len(m))))[:2 * frames]
    return np.ascontiguousarray(m.reshape(frames, 2).mean(1), dtype=np.float32)


def normalise(text):
    return parse(text).text


def load_renderer(path, device=None):
    """a renderer checkpoint as {'ema': state, 'args': training arguments}: a .pt file of train_v6.py, or .safetensors with renderer_config.json beside it"""
    path = Path(path)
    if path.suffix == '.safetensors':
        from safetensors.torch import load_file
        cfg = path.with_name('renderer_config.json'); state = load_file(str(path)); args = json.loads(cfg.read_text())['args'] if cfg.exists() else {}
        if any(k.endswith(small.Q) for k in state):            # a small bundle: 8-bit weights
            return dict(ema=small.unpack(state, empty=device is not None and torch.device(device).type == 'cpu'), args=args, packed=state)
        return dict(ema=state, args=args)
    return torch.load(path, map_location='cpu', weights_only=True)


class Engine:
    def __init__(self, renderer=RENDERER, vocoder=None, timing=TIMING, prior=PRIOR, device='cuda:0', tempo=TEMPO, g2p=True, en_pauses='keep', split_words=True, spread=1.0, rec=REC, numbers=True, t2u=T2U, nan_verify=0, nan_stress=None, nan_guidance=None, timing_temperature=0.8, flow_dtype=None, tail_guidance=TAIL_GUIDANCE, tail_guidance_nan=TAIL_GUIDANCE_NAN,
                 end_pause=END_PAUSE, end_pause_nan=END_PAUSE_NAN, read_as=READ_AS, mlx=False, en_stress=EN_STRESS, pitch_retries=PITCH_RETRIES, pitch_speed=PITCH_SPEED, pauses=None):
        from jinja2 import Environment, StrictUndefined
        from barbet_speech.checkpoint_adapter import load_release
        self.dev = dev = torch.device(device)
        self.tail_guidance = None if tail_guidance is None else tuple(float(x) for x in tail_guidance)      # TAIL_GUIDANCE
        self.tail_guidance_nan = None if tail_guidance_nan is None else tuple(float(x) for x in tail_guidance_nan)      # TAIL_GUIDANCE_NAN
        if en_stress not in ('timing', 'both'):
            raise ValueError(f"en_stress must be 'timing' or 'both', not {en_stress!r}")
        self.en_stress = en_stress                              # EN_STRESS
        self.pitch_retries = int(pitch_retries or 0)            # PITCH_RETRIES
        self.pitch_speed = float(pitch_speed or 0)              # PITCH_SPEED
        self.end_pause = None if end_pause is None else float(end_pause); self.end_pause_nan = None if end_pause_nan is None else float(end_pause_nan)      # END_PAUSE
        self.read_as = dict(read_as or {}); assert all(len(k) == len(v) == 1 for k, v in self.read_as.items()), 'READ_AS: one character for one'      # READ_AS
        self.small = small.config(G)                           # small.py: the bundle is the small one (None = the full bundle)
        self.steps = self.small['steps'] if self.small else STEPS      # Euler steps when the caller gives none
        vocoder = Path(vocoder or G / ('codec32_semantic_vae.safetensors' if self.small else 'codec32_semantic_vae.pt'))
        if prior and not Path(prior).exists() and self.small:  # the small bundle has no voice prior: its default voice stands in
            prior = None
        self.default_voice = np.load(G / 'default_voice.npy') if self.small else None
        ck = load_renderer(renderer, dev)
        self.renderer_path = renderer
        ck_args = ck.get('args', {})
        self.has_stress = 't1' in ck.get('args', {})            # trained with prominence labels (train_v4c.py)
        self.anchor = 'zh' if ck.get('args', {}).get('anchor_zh') else bool(ck.get('args', {}).get('anchor'))    # trained with word / character anchors (renderer-v6/anchor.py): the same layout at inference
        self.has_known = 'p_known' in ck.get('args', {})        # trained to continue from a known acoustic prefix (train_v4d.py)
        self.english = ck['ema']['score.phone.weight'].shape[0] > 140      # trained on code-switch data: 39 English phones (renderer-v6)
        if self.english:
            sys.path.insert(0, str(HERE.parent / 'renderer-v6'))
            from model_v6 import build_system_v6
            self.system, meta, self.vocab = build_system_v6(ck['ema'], dev)
        else:
            self.system, meta, _ = build_system_v4(V2_INIT, ck['ema'], dev); self.vocab = meta['phone_vocabulary']
        enable_known(self.system); self.system.eval().requires_grad_(False)
        if 'packed' in ck and dev.type == 'cpu':
            del ck['ema']; small.trim_memory(); small.use_8bit(self.system, ck['packed'])
        del ck
        self.has_rec = hasattr(self.system.flow, 'rec_in'); self.rec = None; self.set_rec(rec)      # v6f: recording condition as an input of its own
        self.nan_mode, self._nan_attempt = False, 0
        self.nan_stress = bool(ck_args.get('nan_labels')) if nan_stress is None else nan_stress      # prominence input on Taiwanese units: only a renderer trained with labels on them (train_v6.py --nan-labels)
        self.nan_base = 'nan'; self.tl2u_path = TL2U; self._tl = None; self.tl_guidance = 2.0      # nan_base 'zh': a Mandarin sentence with Tâi-lô stretches (plain text = Mandarin phones)
        self.nan_guidance = NAN_GUIDANCE if nan_guidance is None else nan_guidance      # text guidance of the text -> units model (1 = none)
        self.t2u, self.nan_verify, self.nan = t2u, nan_verify, None      # Taiwanese ([台語] at the start of the text): nan/engine_nan.NanTTS, made on first use;
                                                                 # nan_verify = N: generate / let Breeze-ASR-26 listen / retry, up to N candidates per chunk
        self.numbers = numbers                              # how integers are read: decided on the Barbet states (reading/num_reader.py); False = by the front end's rule
        self.vowels = vowel_set([s for s in self.vocab if not s.startswith('en_')]) | {s for s in self.vocab if s.startswith('en_') and unstressed(s)[3:] in EN_VOWELS}; st = phone_stats()
        self.elasticity = {p: float(np.clip(st[p][2], 0.4, 1.5)) if p in st else 1.0 for p in self.vocab}
        self.sem = small.load_semvae(vocoder, dev) if vocoder.suffix == '.safetensors' else load_semvae(vocoder, dev)[0]; self.tm, _ = load_timing(timing, dev)
        # the timing model has its own symbol table (v7: stressed English vowels); a model without them is given the plain vowel
        self.tvocab = vocabulary_of(self.tm); self.lex = StressLexicon() if ('en_AA1' in self.vocab or 'en_AA1' in self.tvocab) else None
        self.timing_flow = hasattr(self.tm, 'x_in'); self.timing_temperature = timing_temperature; self.tempo_cal = TEMPO_CAL * (1 - min(timing_temperature, 1.0) ** 2) if self.timing_flow else TEMPO_CAL
             # timing_flow.TimingFlow: lengths and pauses are sampled (0 = the regular plan)
        self.has_tempo = isinstance(self.tm, TimingModel7); self.tempo_stats = tempo_stats() if self.has_tempo else None; self.tempo = None
        # Taiwanese as PHONES (nan/tl_phones.py): the renderer and the timing model both have the Tâi-lô rows -> texts with [台語] take the phone path
        sys.path.insert(0, str(HERE.parent / 'nan'))
        from tl_phones import ROW as TL_ROW
        from tl_phones import ROW_S as TL_ROW_S, BASE_OF as TL_BASE
        self.tl_rows = {**TL_ROW, **TL_ROW_S}; last = max(TL_ROW.values()); self.tl_last = last; self.tl_ok = last in self.vocab and last in self.tvocab; self.tl_tag = None; self.tlf = None; self.tl_link = None; self.tl_place = None
        self.noise = 1.0                                   # scale of the flow's starting noise (sample_scaled)
        self.zh2tw = True; self._zh2tw = None             # Mandarin -> written Taiwanese before the Taiwanese front end (tw_text)
        self.tl_base = TL_BASE; self.tl_sandhi = max(TL_ROW_S.values()) in self.vocab      # sandhi rows (syllables inside a word): renderers without them, and the timing model, get the plain row (BASE_OF)
        self.tmu = mu_table(self.tvocab, self.tempo_stats) if self.has_tempo else None
        self.tempo_est = load_tempo(tempo, dev) if (self.has_tempo and tempo and Path(tempo).exists()) else None
        if small.config(RELEASE):
            self.lm, self.tok = small.load_text_encoder(RELEASE, str(dev))
        else:
            self.lm, self.tok = load_release(RELEASE, device=str(dev)); self.lm.requires_grad_(False).eval()
        self.tmpl = Environment(undefined=StrictUndefined).from_string((Path(RELEASE) / 'chat_template.jinja').read_text())
        if self.small:
            small.trim_memory()
        self.cam = CamPlus(4); self.fe_cache = {}; self.prior = None
        # English words that CMUdict and the rules do not read (brand names, people): hand lexicon / pronunciation the aligner voted for in
        # the corpus / letter-to-phone model (renderer-v6/english_g2p.py) instead of letter names.  g2p=False: letter names as before.
        self.reader = Reader(model=True) if (g2p and self.english and (HERE.parent / 'renderer-v6/models/g2p.pt').exists()) else None
        # pauses='punct': pauses inside a text follow its punctuation only, whatever the timing model plans.  For a text encoder with very few
        # blocks (small.py): a pause at a comma needs a state that has seen the comma, and without any block none has.  'model' = the plan.
        # None = the setting of a small bundle ('pauses' in small.json), else 'model'
        self.styles = small.load_styles(G / small.STYLES)      # description -> its style vectors [1,2,1536], computed before (style)
        self.pauses = pauses or (self.small or {}).get('pauses', 'model'); assert self.pauses in ('model', 'punct'), self.pauses
        # en_pauses='trim': a planned pause next to an English word with no punctuation there is dropped.  The timing model plans one after
        # most English words (encoder [190 ms] ... token [370 ms] ...) because the training alignments have them: a <silence> follows
        # 26.5 % of English words against 18.2 % of Mandarin ones, and 35-47 % of those are not silent in the audio (alignment error at
        # the edge of a word aligned with Mandarin proxy phones; analysis-weak/en_pause.py).  'keep' (default) = the plan as it is: on
        # cs-sel (378 records) trimming changes nothing for the recognisers (CER +0.06, English words -0.2 to -0.9 points) and it can
        # cut the end of a word ('learning rate' + Mandarin: the renderer learned to put the release into that 'silence').  The fix
        # belongs in the training labels (renderer-v6/fix_en_sil.py).  An integer = such pauses are capped at that many 10 ms ticks.
        # split_words: a real compound that the reader splits differently from the lexicon (pretrain = pre + train; english_g2p how =
        # 'split', both parts dictionary words) is written as two words for the language model and the timing model.
        self.en_pauses = en_pauses; self.split_words = split_words and self.reader is not None
        # spread: the timing model is a median regression, so inside an utterance its durations vary less than speech does (s.d. of the
        # log duration against the mean of the phone type: 0.37 predicted, 0.54 in the labels; train_timing_v7.py --eval).  spread > 1
        # multiplies each phone's deviation from the utterance mean (1.45 restores the spread of real speech); 1.0 = the plan as it is.
        self.spread = spread
        self.auto_prominence = 0.0   # > 0: syllables the timing plan lengthens most get the prominence label the renderer was trained with (share x this)
        self.pstats = phone_stats()
        if prior:
            from voice_prior import load_prior
            self.prior = load_prior(prior, dev)
        # sampling (fast_flow.py): per-chunk constants computed once, guidance as one batch of two.  flow_dtype None = float32 (same latent
        # as model_v2.sample to rounding); torch.float16 / torch.bfloat16 = autocast, faster on a GPU (docs/inference.md, Speed)
        self.flow_dtype = flow_dtype or torch.float32
        self.wm_device = str(dev) if dev.type in ('cuda', 'mps') else 'cpu'      # the watermark runs where the engine runs
        # mlx=True (Apple silicon, with device='mps'): the flow and the Barbet text encoder run with MLX (mlx_backend.py; True or a dict
        # of mlx_backend.enable options).  The rest of the engine is unchanged.
        self.flow_mlx = self.text_mlx = None
        if mlx:
            if self.small:
                raise ValueError('mlx=True needs the full bundle')
            from mlx_backend import enable
            enable(self, **(mlx if isinstance(mlx, dict) else {}))

    def set_rec(self, rec=None):
        """recording condition the output should have (v6f checkpoints; ignored by older ones): None = unspecified (the model reads it from
        the speaker embedding, as before), a preset name of renderer-v6/models/rec_presets.json ('studio'), a dict {column: value} or a list of
        values in the order of model_v6.REC_COLS (NaN = that column unspecified).  Columns: the recording (utmos, sig, bak, ovrl, floor, b4_8, b6_8) and
        the delivery (f0_med semitones above 100 Hz, f0_sd, f0_final, f0_slope, peak_sd, e_sd, hnr), then bgm (0 / 1), happy, angry (0-1); see renderer-v6/rec_cond.py"""
        if rec is None or not self.has_rec:
            self.rec = None; return
        from model_v6 import REC_COLS
        if isinstance(rec, str):
            rec = json.loads((HERE.parent / 'renderer-v6/models/rec_presets.json').read_text())[rec]
        n = len(self.system.flow.rec_mean); assert not isinstance(rec, dict) or set(rec) <= set(REC_COLS[:n]), rec
        v = [rec.get(c, float('nan')) for c in REC_COLS[:n]] if isinstance(rec, dict) else list(rec)
        x = torch.tensor([v], dtype=torch.float32, device=self.dev); self.rec = (torch.nan_to_num(x), torch.isfinite(x))

    def render_ids(self, messages):
        return self.tok.encode(self.tmpl.render(messages=messages, add_generation_prompt=True, bos_token='<s>', eos_token='</s>'), add_special_tokens=False).ids

    def states(self, ids):
        if self.text_mlx is not None:
            return self.text_mlx(ids)
        return self.lm.model(input_ids=torch.tensor([ids], device=self.dev), attention_mask=torch.ones(1, len(ids), dtype=torch.long, device=self.dev),
                             use_cache=False, return_dict=True).last_hidden_state[0].float()

    def style_of(self, hs, shift):
        """style vectors of a voice description [1,2,1536]: mean of the states of its block (tokens 1..shift), and the last of them"""
        x = torch.stack([hs[1:shift + 1].mean(0), hs[shift]])[None]
        return x if self.small is None else self.lm.style(x)

    def style(self, description, hs, shift):
        """style vectors of a description: the saved ones of `styles` when it is one of them, else style_of its states.  The text encoder reads
        from left to right, so the vectors of a description are the same for every text and can be computed once by the full encoder"""
        saved = self.styles.get(description)
        return self.style_of(hs, shift) if saved is None else saved.to(self.dev)

    @torch.inference_mode()
    def sample_voice(self, description=None, seed=0, guidance=PRIOR_GUIDANCE, temperature=PRIOR_TEMPERATURE):
        """speaker embedding [1,192] from the voice prior (the style vector only depends on the description block of the prompt)"""
        style = None
        if description:
            iu = self.render_ids([{'role': 'user', 'content': '好'}]); ids = self.render_ids([{'role': 'system', 'content': description}, {'role': 'user', 'content': '好'}])
            shift = len(ids) - len(iu); hs = self.states(ids[:shift + 1])
            style = self.style(description, hs, shift)
        return self.prior.sample(style, 1, seed % (2 ** 31), guidance, temperature=temperature)

    def frontend(self, text, overrides=()):
        """phones + token bindings of one chunk, from one persistent front-end process in the MFA environment (started on first use)"""
        key = (text, json.dumps(overrides, ensure_ascii=False))
        if key not in self.fe_cache:
            if getattr(self, 'fe_proc', None) is None or self.fe_proc.poll() is not None:
                script = [str(HERE.parent / 'renderer-v6/mfa_py.sh'), 'frontend_cs.py'] if self.english else [str(HERE / 'mfa_py.sh'), 'frontend.py']
                self.fe_proc = subprocess.Popen(script + ['--serve'], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
                for line in self.fe_proc.stdout:
                    if line.strip() == 'READY':
                        break
                else:
                    raise RuntimeError('front end did not start')
            self.fe_proc.stdin.write(json.dumps(dict(text=text, overrides=list(overrides)), ensure_ascii=False) + '\n'); self.fe_proc.stdin.flush()
            for line in self.fe_proc.stdout:
                if line.startswith('{'):
                    o = json.loads(line); break
            else:
                raise RuntimeError('front end stopped')
            if 'error' in o:
                raise Unsupported(f'front end cannot read {text!r}: {o["error"]}')
            self.fe_cache[key] = o
        return self.fe_cache[key]

    def end_ticks(self):
        """END_PAUSE of what is being rendered (END_PAUSE_NAN for Taiwanese) in ticks; None = the planned end"""
        end = getattr(self, 'end_pause_nan', END_PAUSE_NAN) if (getattr(self, 'nan_mode', False) or getattr(self, 'tl_tag', None)) else getattr(self, 'end_pause', END_PAUSE)
        return None if end is None else int(round(end * 100))

    def zh_text(self, text, keep=()):
        """the text as the Mandarin front end is given it: the READ_AS characters replaced (same length, so every offset stays), except
        inside the `keep` spans [(a, b, ...)] (Tâi-lô stretches, which are not read by that front end)"""
        table = getattr(self, 'read_as', READ_AS)
        if not table or not any(c in table for c in text):
            return text
        return ''.join(c if any(k[0] <= i < k[1] for k in keep) else table.get(c, c) for i, c in enumerate(text))

    def tl_units(self, reading, rate=1.0, attempt=0):
        """Tâi-lô text (tone marks or digits) -> (units, frames per run) from the Tâi-lô -> units model"""
        sys.path.insert(0, str(HERE.parent / 'nan'))
        from tailo_text import parse as tl_parse
        from tl2u import TL2U as Model, encode_text
        if self._tl is None:
            self._tl = (Model.load(self.tl2u_path, self.dev), torch.load(self.tl2u_path, map_location='cpu', weights_only=True)['vocab'])
        m, vocab = self._tl; syl = tl_parse(reading); x = encode_text(vocab, syl); bad = [q for q, r in zip(syl, x) if not r.any()]
        if not syl or bad:
            raise Unsupported('not Tâi-lô syllables: ' + (' '.join(bad) or repr(reading)))
        x = torch.as_tensor(x, device=self.dev)[None]; mask = torch.ones(1, x.shape[1], dtype=torch.bool, device=self.dev); e = m.edges
        rb = m.rate_bin([float(e[e.numel() // 2]) / max(rate, 1e-3)]).to(self.dev); g = torch.Generator(device=self.dev).manual_seed(2000 + attempt) if attempt else None
        units, durs = m.generate(x, x[..., 0], mask, rb, temperature=0.7 if attempt else 0.0, top_k=20 if attempt else 0, generator=g, guidance=self.tl_guidance)[0]
        if not units:
            raise ValueError('the Tâi-lô -> units model gave nothing for ' + repr(reading))
        return units, durs

    def nan_front(self, text, ctl, description, rate):
        """The unit front end of a chunk.  Pieces, in text order, become ONE sequence of unit rows and phone rows with one table of Barbet states:
          'nan'  plain text of a `[台語]` chunk: NanTTS.front (text -> units model)
          'tl'   a stretch with a Tâi-lô reading ([多謝]{台:to-siā}): Tâi-lô -> units model (tl_units); its Barbet states are those of the
                 bracketed text in the Mandarin reading of the chunk
          'ph'   phones with the lengths, pauses and Barbet states of the Mandarin / English front end and timing model run on the same chunk:
                 English words inside Taiwanese (nan_base 'nan'), or everything that is not Tâi-lô in a Mandarin sentence (nan_base 'zh')."""
        nt = self.nan_tts(); zh = self.nan_base == 'zh'; tls = sorted((sp['a'], sp['b'], sp['tl']) for sp in ctl.get('spans', []) if sp.get('tl'))
        latin = [(m.start(), m.end()) for m in NAN_LATIN.finditer(text) if not any(x < m.end() and m.start() < y for x, y, _ in tls)] if (self.english and not zh) else []
        if not zh and not latin and not tls:
            return nt.front(text, ctl, description, rate, self._nan_attempt)
        marks = sorted([(a, b, 'tl', r) for a, b, r in tls] + [(a, b, 'ph', None) for a, b in latin]); parts = []; cur = 0; fill = 'ph' if zh else 'nan'
        for a, b, kind, r in marks:
            if a > cur:
                parts.append((fill, cur, a, None))
            parts.append((kind, a, b, r)); cur = max(cur, b)
        if cur < len(text):
            parts.append((fill, cur, len(text), None))
        U, hs_in, rb = [], None, None
        if any(k == 'ph' for k, *_ in parts):                      # the Mandarin / English reading of the chunk; the characters of the Tâi-lô stretches are not read
            safe = list(text)                                      # (Taiwanese writing has characters the Mandarin front end does not know): a placeholder of the same length
            for x, y, _ in tls:
                safe[x:y] = '的' * (y - x)
            self.nan_mode = False
            try:
                info, rb, _, _ = self._prepare(''.join(safe), description if zh else None, None, rate)
            finally:
                self.nan_mode = True
            U = info['units']; hs_in = rb['barbet_states'][0]
        if tls:                                                    # Barbet states of the text as written, for the unit rows of the Tâi-lô stretches
            prompt = self.tmpl.render(messages=[{'role': 'user', 'content': text}], add_generation_prompt=True, bos_token='<s>', eos_token='</s>'); off = prompt.index(text)
            enc = self.tok.encode(prompt, add_special_tokens=False); hs_tx = self.states(enc.ids); offs = [(x - off, y - off) for x, y in enc.offsets]
        hs, phones, token, char_of, dur, aligned, style, prefix_token, base = [], [], [], [], [], True, None, None, 0
        for kind, a, b, reading in parts:
            if kind == 'ph':
                if zh:                                               # Mandarin / English phones and the pauses the timing model planned after them (and before the first one)
                    idx = [j for j, u in enumerate(U) if (a <= u[3] < b) or (u[3] < 0 and ((j == 0 and a == 0) or (j > 0 and a <= next((U[i][3] for i in range(j - 1, -1, -1) if U[i][3] >= 0), -1) < b)))]
                else:
                    idx = [j for j, u in enumerate(U) if u[0].startswith('en_') and a <= u[3] < b]
                if not idx:
                    continue
                hs.append(hs_in[idx]); phones += [U[j][0] for j in idx]; dur += [U[j][1] for j in idx]; last = a
                for j in idx:
                    last = U[j][3] if U[j][3] >= 0 else last; char_of.append((last, last + 1) if zh else (a, b))
                token += list(range(base, base + len(idx))); base += len(idx)
            elif kind == 'tl':
                units, durs = self.tl_units(reading, rate, self._nan_attempt); n = len(units); idx = [j for j, (x, y) in enumerate(offs) if y > x and x < b and y > a] or [min(range(len(offs)), key=lambda j: abs(offs[j][0] - a))]
                d = np.asarray(durs, np.int64); end = np.cumsum(d); pick = np.minimum(((end - d / 2) / end[-1] * len(idx)).astype(np.int64), len(idx) - 1)
                hs.append(hs_tx[[idx[int(q)] for q in pick]]); phones += [f'nan_u{int(u):03d}' for u in units]; dur += [int(2 * x) for x in durs]; char_of += [(a, b)] * n
                token += list(range(base, base + n)); base += n
            elif SPOKEN.search(text[a:b]) or re.search(r'[0-9]', text[a:b]):
                c = dict(spans=[dict(sp, a=max(sp['a'], a) - a, b=min(sp['b'], b) - a) for sp in ctl.get('spans', []) if sp.get('say') and sp['a'] < b and sp['b'] > a], pauses=[])
                F = nt.front(text[a:b], c, description, rate, self._nan_attempt); hs.append(F['hs']); phones += F['phones']; dur += [int(x) for x in F['dur']]
                char_of += [(ca + a, cb + a) for ca, cb in F['char_of']]; token += [int(t) + base for t in F['token']]; aligned = aligned and F['aligned']
                if style is None:
                    style = F['style']; prefix_token = base + F['prefix_token'] + F['shift']
                base += F['hs'].shape[0]
        if not phones:
            raise Unsupported('no speakable text')
        if zh:
            style, prefix_token = (rb['style'] if rb is not None else torch.zeros(1, 2, 1536, device=self.dev)), 0
        elif style is None:                                        # no plain Taiwanese text in the chunk
            style = torch.zeros(1, 2, 1536, device=self.dev); prefix_token = 0
        return dict(phones=phones, token=np.asarray(token, np.int64), char_of=char_of, dur=np.asarray(dur, np.int64), hs=torch.cat(hs), shift=0, style=style,
                    prefix_token=prefix_token, lm_text=text if zh else NAN_TAG + text, aligned=aligned)

    def nan_tts(self):
        if not any(k.startswith('nan_u') for k in self.vocab):
            raise Unsupported('this renderer has no Taiwanese units (a v6g checkpoint is needed for texts that start with ' + NAN_TAG + ')')
        if self.nan is None:
            sys.path.insert(0, str(HERE.parent / 'nan'))
            from engine_nan import NanTTS
            self.nan = NanTTS(self, self.t2u, self.nan_guidance)
        return self.nan

    def nan_numerals(self, text):
        """Taiwanese: the digits that are left after the number reader (place-value readings) written as numerals, as the training transcripts write them"""
        sys.path.insert(0, str(HERE.parent / 'reading'))
        from num_pairs import cardinal
        return re.sub(r'\d+', lambda m: ''.join('零一二三四五六七八九'[int(c)] for c in m.group()) if m.group().startswith('0') or len(m.group()) > 12 else cardinal(int(m.group())), text)

    def number_reader(self):
        if self.numbers is True:
            sys.path.insert(0, str(HERE.parent / 'reading'))
            from num_reader import NumberReader
            self.numbers = NumberReader(self) if (HERE.parent / 'reading/models/num_head.pt').exists() else False
        return self.numbers or None

    def split_compounds(self, text):
        """'pretrain' -> 'pre train' for the compounds the reader splits into two dictionary words differently from the lexicon"""
        def sub(m):
            k = self.reader.split_at(m.group())
            return m.group()[:k] + ' ' + m.group()[k:] if k else m.group()
        return re.sub(r"[A-Za-z][A-Za-z']{5,}", sub, text)

    def close(self):
        if getattr(self, 'fe_proc', None) is not None and self.fe_proc.poll() is None:
            self.fe_proc.stdin.close(); self.fe_proc.wait(timeout=30)

    def decode(self, z, frames=None):
        """latent [1,T,32] -> waveform of the first `frames` (default all) latent frames.  Three copies of the last frame are appended
        and cut off again: the decoder's inverse STFT has no later window to overlap with at the very end, and without the padding
        the last 10-20 ms of every chunk came out about 17 dB louder than the speech (an audible click)."""
        T = z.shape[1] if frames is None else frames
        return self.sem.decode(torch.cat([z, z[:, -1:].expand(-1, DEC_PAD, -1)], 1))[0].float()[:T * 320]

    def embed(self, reference):
        """reference: path or (waveform, sample rate) -> CAM++ embedding [1,192] on the device"""
        y, sr = sf.read(reference, dtype='float32', always_2d=True) if isinstance(reference, (str, Path)) else (np.asarray(reference[0], np.float32).reshape(-1, 1), reference[1])
        y = y.mean(1); y = soxr.resample(y, sr, 16000) if sr != 16000 else y
        return torch.from_numpy(self.cam(y))[None].to(self.dev)

    @torch.inference_mode()
    def estimate_tempo(self, reference):
        """reference recording -> standardised (tau, pi) of its speaker [1,2] (None without a v7 timing model / estimator, or under 1.5 s)"""
        if self.tempo_est is None or reference is None:
            return None
        y, sr = sf.read(reference, dtype='float32', always_2d=True) if isinstance(reference, (str, Path)) else (np.asarray(reference[0], np.float32).reshape(-1, 1), reference[1])
        y = y.mean(1); y = soxr.resample(y, sr, 16000) if sr != 16000 else y; y = y[:30 * 16000]; y = y[:len(y) - len(y) % 320]
        if len(y) < 24000:
            return None
        w = torch.from_numpy(np.ascontiguousarray(y))[None].to(self.dev)
        with torch.autocast('cuda', enabled=False):
            m = (self.sem.feat.logmel(w.float()) - self.sem.feat.mean) / self.sem.feat.std
        return self.tempo_est(m, torch.tensor([m.shape[1]], device=self.dev)).float().clamp(-3, 3)

    def set_tempo(self, tempo=None, reference=None):
        """tempo condition of the following chunks (v7 timing model): 'ref' = estimated from the reference, (tau, pi) in standard
        deviations of the code-switch corpus (tau > 0 slower, pi > 0 more pausing), 'none' = not given (the model's own average for
        the voice and description, as in v6), None = 'ref' with a reference, otherwise 'none'."""
        if not self.has_tempo or tempo == 'none':
            self.tempo = None; return
        if tempo is None or tempo == 'ref':
            self.tempo = self.estimate_tempo(reference)
        else:
            self.tempo = torch.tensor([[float(tempo[0]), float(tempo[1])]], device=self.dev)

    def prominence(self, phones, syl_of, d):
        """Prominence labels from the plan itself.  Training labelled a syllable from its energy and its duration residual (train_v4c.py:
        12 % label 1, 2 % label 2, all 0 in half of the utterances); inference has no audio, so the duration residual of the plan
        decides alone: the syllables the timing model lengthens most get the labels, in the trained shares x auto_prominence."""
        keys = sorted(set(syl_of)); idx = np.array([keys.index(k) for k in syl_of]); n = len(keys); lab = np.zeros(len(phones), np.int64)
        if n < 5:
            return lab
        z = np.array([(np.log(max(float(x), 1.0)) - self.pstats.get(ph, (1.8, 0.5))[0]) / max(self.pstats.get(ph, (1.8, 0.5))[1], 0.2) for ph, x in zip(phones, d)])
        score = np.array([z[idx == k].mean() for k in range(n)]); order = np.argsort(-score)
        n2 = int(round(0.02 * self.auto_prominence * n)); n1 = int(round(0.14 * self.auto_prominence * n))
        cls = np.zeros(n, np.int64); cls[order[:n1]] = 1; cls[order[:n2]] = 2
        return cls[idx]

    def zh2tw_client(self, url):
        """[Mandarin sentences] -> [written Taiwanese] through the server of nan/zh2tw_serve.sh; a sentence the server fails on stays as it is"""
        import urllib.request
        sys.path.insert(0, str(HERE.parent / 'nan'))
        from zh2tw import Examples, clean
        ex = Examples(hints=False)

        def ask(sents):
            out = []
            for s_ in sents:
                try:
                    req = urllib.request.Request(url.rstrip('/') + '/v1/chat/completions', json.dumps(dict(model='zh2tw', messages=ex.messages(s_, 16), temperature=0.0, max_tokens=160, chat_template_kwargs={'enable_thinking': False})).encode(), {'Content-Type': 'application/json'})
                    out.append(clean(json.loads(urllib.request.urlopen(req, timeout=60).read())['choices'][0]['message']['content'], s_))
                except Exception:
                    out.append(s_)
            return out
        return ask

    def tw_text(self, text):
        """Mandarin sentences of a `[台語]` text -> written Taiwanese, where a translation is known (nan/zh2tw.py writes nan/data/zh2tw.json;
        self.zh2tw = False: off; a callable [sentences] -> [臺文]: asked for what the table does not have).  A sentence that is already
        written Taiwanese, or carries a {台:...} reading, stays as it is."""
        if not self.zh2tw or '{' in text:
            return text
        if self._zh2tw is None:
            p = HERE.parent / 'nan/data/zh2tw.json'; self._zh2tw = json.loads(p.read_text()) if p.exists() else {}
        TW = TW_ONLY
        parts = [x for x in re.split(r'(?<=[。！？!?])', text) if x]; todo = [x for x in parts if x.strip() and not (set(x) & TW) and x.strip() not in self._zh2tw]
        if todo and not callable(self.zh2tw) and os.environ.get('ZH2TW_URL'):      # a translation server is up (nan/zh2tw_serve.sh): ask it for what the table lacks
            self.zh2tw = self.zh2tw_client(os.environ['ZH2TW_URL'])
        if todo and callable(self.zh2tw):
            self._zh2tw.update(zip([x.strip() for x in todo], self.zh2tw([x.strip() for x in todo])))
        whole = self._zh2tw.get(text.strip())
        return whole if whole and not (set(text) & TW) else ''.join(self._zh2tw.get(x.strip(), x) if not (set(x) & TW) else x for x in parts)

    def tl_links(self, text, groups, spans):
        """per group of the Taiwanese front end, per syllable: is it joined to the next syllable of its word (tl_phones.ROW_S)?  A {台:...}
        reading written with hyphens says so itself; otherwise the word list (nan/tl_words.py) on the Han characters; a reading that is not one
        syllable per character (the Mandarin word list: 今天 -> kin-á-ji̍t) counts as one word."""
        from tailo_text import parse_links
        if self.tl_link is None:
            from tl_words import Linker
            self.tl_link = Linker()
        n = len(text); joined = [False] * n; run = []; zh = getattr(self.tlf, 'zh_spans', set()) if self.tlf is not None else set(); block = {i for a, b in zh for i in range(a, b)} | {i for a, b, _ in spans for i in range(a, b)}
        for i in range(n + 1):                                 # the word list over every run of Han characters (not across a Mandarin word that was replaced, or a marked stretch)
            if i < n and TL_HAN.match(text[i]) and i not in block:
                run.append(i); continue
            if run:
                for j, x in zip(run, self.tl_link([text[j] for j in run])):
                    joined[j] = x
            run = []
        own = {}                                               # characters of a marked stretch whose reading has hyphens: its own word structure
        for a, b, tl in spans:
            syl, link = parse_links(tl); ch = [i for i in range(a, b) if TL_HAN.match(text[i])]
            if len(ch) == len(syl):
                own.update(zip(ch, link if '-' in tl else self.tl_link([text[i] for i in ch])))      # no hyphens written: the word list on the stretch's own characters
            elif '-' in tl:
                own[(a, b)] = link
        out = []
        for a, b, syl in groups:
            if (a, b) in zh:
                out.append([True] * (len(syl) - 1) + [False])
            elif b - a == len(syl):
                out.append([own.get(i, joined[i]) for i in range(a, b)])
            else:
                out.append(own.get((a, b)) if len(own.get((a, b), ())) == len(syl) else [True] * (len(syl) - 1) + [False])
        for k in range(len(out) - 1):                          # a join never runs into a group that does not follow directly
            if out[k] and out[k][-1] and groups[k + 1][0] != groups[k][1]:
                out[k][-1] = False
        if out and out[-1]:
            out[-1][-1] = False
        return out

    def tl_frontend(self, text, ctl):
        """Taiwanese text -> the front end's structure with Tâi-lô phones (nan/tl_front.py: the caller's {台:...} readings, Mandarin words that
        Taiwanese says differently, the reading table).  One word per syllable where a stretch has one syllable per character, otherwise
        one word per stretch; token = that of the (first) character in the prompt.  Word boundaries come from the Mandarin front end."""
        from tl_phones import symbols_of
        if self.tlf is None:
            from tl_front import TLFront
            self.tlf = TLFront()
        try:
            seg = [tuple(w['span']) for w in self.frontend(text, [])['words']]
        except Exception:
            seg = None                                       # characters the Mandarin front end cannot read: no word boundaries
        groups, unknown = self.tlf(text, [(sp['a'], sp['b'], sp['tl']) for sp in ctl.get('spans', []) if sp.get('tl')], seg)
        if self.tl_place:
            groups = self.place_readings(text, groups, [(sp['a'], sp['b']) for sp in ctl.get('spans', []) if sp.get('tl')])
        if not groups:
            raise Unsupported('no Taiwanese reading for this text: ' + text[:40])
        prompt = self.tmpl.render(messages=[{'role': 'user', 'content': text}], add_generation_prompt=True, bos_token='<s>', eos_token='</s>'); off = prompt.rindex(text)
        enc = self.tok.encode(prompt, add_special_tokens=False); tok_of = lambda c: next(q for q, (x, y) in enumerate(enc.offsets) if x <= off + c < y); words = []
        links = self.tl_links(text, groups, [(sp['a'], sp['b'], sp['tl']) for sp in ctl.get('spans', []) if sp.get('tl')])
        for (a, b, syl), link in zip(groups, links):
            rows = [[self.tl_rows[x] for x in symbols_of(s, l)] for s, l in zip(syl, link)]
            if b - a == len(syl):
                words += [dict(span=(a + k, a + k + 1), word=text[a + k], phones=r, token=tok_of(a + k), lang='nan', syl=[syl[k]]) for k, r in enumerate(rows)]
            else:
                words.append(dict(span=(a, b), word=text[a:b], phones=[x for r in rows for x in r], token=tok_of(a), lang='nan', syl=syl))
        return dict(words=words, n_tokens=len(enc.ids), prefix_token=min(w['token'] for w in words) - 1, lm_text=text, unknown=unknown)

    def place_accent(self, description):
        """a place in the voice description of a `[台語]` text ('臺北腔', '用宜蘭口音', '南部', see nan/accent_region.py) -> (place, the
        description with the accent words the model was trained with in its stead, e.g. '語氣溫和，腔調：偏泉、日字讀l'); no place -> (None, description)"""
        sys.path.insert(0, str(HERE.parent / 'nan'))
        import accent_region as AR
        place, rest = AR.place_of(description)
        return (place, '，'.join(x for x in (rest, '腔調：' + AR.FEATURE[place]) if x)) if place else (None, description)

    def place_readings(self, text, groups, spans):
        """the readings of self.tl_place for the stretches that the front end read itself (one syllable per character); a reading the
        caller gave ({台:...}) stays as it is"""
        import accent_region as AR
        from tl_phones import symbols_of
        out = []
        for a, b, syl in groups:
            if b - a == len(syl) and not any(x < b and a < y for x, y in spans):
                syl = [r if symbols_of(r) is not None else s for s, r in ((s, AR.reading(c, s, self.tl_place)) for c, s in zip(text[a:b], syl))]
            out.append((a, b, syl))
        return out

    def tl_splice(self, text, ctl, tls):
        """the ordinary front end's result with the words inside the Tâi-lô stretches replaced by Tâi-lô phones (one word per syllable where the
        stretch has one syllable per character).  The front end reads the text as written; where it cannot (Taiwanese characters), the
        stretch is shown to it as 的 (same length), and that is then also what the prompt says."""
        from tl_phones import symbols_of
        from tailo_text import parse as tl_parse
        pr = [[s['a'], s['b'], s['pron']] for s in ctl['spans'] if s.get('pron')]
        try:
            f = self.frontend(self.zh_text(text, tls), pr)
        except Unsupported:
            safe = list(self.zh_text(text, tls))
            for a, b, _ in tls:
                safe[a:b] = [c if PUNCT.match(c) or c.isspace() else '的' for c in text[a:b]]
            f = self.frontend(''.join(safe), pr); f = dict(f, lm_text=f.get('lm_text', ''.join(safe)))
        words = []; done = set()
        for w in f['words']:
            hit = next((k for k, (a, b, _) in enumerate(tls) if w['span'][0] < b and w['span'][1] > a), None)
            if hit is None:
                words.append(w); continue
            if hit in done:
                continue
            done.add(hit); a, b, tl = tls[hit]; syl = tl_parse(tl); bad = [x for x in syl if symbols_of(x) is None]
            if bad or not syl:
                raise Unsupported('not Tâi-lô syllables: ' + (' '.join(bad) or repr(tl)))
            inside = [x for x in f['words'] if x['span'][0] < b and x['span'][1] > a]; tok = lambda c: next((x['token'] for x in inside if x['span'][0] <= c < x['span'][1]), inside[0]['token'])
            ch = [i for i in range(a, b) if SPOKEN.match(text[i])]; link = self.tl_links(text, [(c, c + 1, [x]) for c, x in zip(ch, syl)] if len(ch) == len(syl) else [(a, b, syl)], [(a, b, tl)]); link = [l for g in link for l in g]
            rows = [[self.tl_rows[y] for y in symbols_of(x, l)] for x, l in zip(syl, link)]
            if len(ch) == len(syl):
                words += [dict(span=(c, c + 1), word=text[c], phones=r, token=tok(c), lang='nan', syl=[x]) for c, r, x in zip(ch, rows, syl)]
            else:
                words.append(dict(span=(a, b), word=text[a:b], phones=[y for r in rows for y in r], token=tok(a), lang='nan', syl=syl))
        return dict(f, words=words)

    def lock_tempo(self, ids, dur, pause, rate=1.0):
        """The plan of the v7 timing model, corrected so that its own tempo features are the requested ones: phone durations are scaled
        until tau matches (at most x0.8 .. x1.25), the pauses inside the chunk until pi matches (x0.7 .. x1.5); then `rate` is applied.
        The model already follows the condition; this removes what is left, so two voices given the same tempo have the same tempo.
        TEMPO_CAL: the plan is a median per phone, so it has less duration variance than speech; at the same mean log duration it is
        shorter (the long tail of real durations is missing) and the tempo estimator hears it as 0.5 s.d. faster than the recording
        it was cloned from (evals/v7/cs-sel-v6b70k-t7-4k).  The constant lengthens every phone by 6.7 % so that the estimator reads the
        same tempo on generated and original audio; it is also applied when no tempo is given (cal_only).  A SAMPLED plan (timing_flow.py)
        has that variance at temperature 1 and none at 0: self.tempo_cal = TEMPO_CAL x (1 - temperature^2)."""
        if self.tempo is None:
            d = dur.astype(np.float64); sp = np.arange(1, len(d)); d[sp] = np.clip(np.round(d[sp] * np.exp(self.tempo_cal) / rate), 2, 80)
            return d.astype(np.int64), np.where(pause > 0, np.clip(np.round(pause / rate), 3, 150), 0).astype(np.int64)
        st = self.tempo_stats; tau = st['tau'][0] + st['tau'][1] * float(self.tempo[0, 0]) + self.tempo_cal; pi = float(np.clip(st['pi'][0] + st['pi'][1] * float(self.tempo[0, 1]), 0.0, 0.45))
        d = dur.astype(np.float64); p = pause.astype(np.float64); sp = np.arange(1, len(d))
        d[sp] *= float(np.clip(np.exp(tau - np.mean(np.log(np.maximum(d[sp], 1.0)) - self.tmu[np.asarray(ids)[sp]])), 0.8, 1.25))
        inner = p[1:-1].sum()
        if inner > 0:
            p[1:-1] *= float(np.clip(pi / (1 - pi) * d[sp].sum() / inner, 0.7, 1.5))
        d[sp] = np.clip(np.round(d[sp] / rate), 2, 80); p = np.where(p > 0, np.clip(np.round(p / rate), 3, 150), 0)
        return d.astype(np.int64), p.astype(np.int64)

    @torch.inference_mode()
    def _prepare(self, text, description=None, emb=None, rate=1.0, ctl=None, total=None, fit='fill', plan_only=False, prefix=None):
        """front end, Barbet, timing plan and flow conditions of one chunk -> (info, renderer batch, cond, unconditional cond).
        prefix = dict(latent [1,K,32], hard, context) that the chunk continues from: the tail of the previous chunk WITH its flow
        conditions, or of a reference recording without (hard / context None).  It is put in front as known frames; info['skip'] = K
        frames to drop from the result.  The conditions matter: a prefix without them does not tell the model that the previous
        chunk ended in a pause, and it keeps making sound in the planned silence at the start of the chunk."""
        dev = self.dev; ctl = ctl or dict(spans=[], pauses=[])
        nan = self.nan_mode
        if nan:                                                # Taiwanese: unit runs from the text -> units model stand where the phones and the timing model are
            F = self.nan_front(text, ctl, description, rate)
            hs, shift, lm_text = F['hs'], F['shift'], F['lm_text']; phones, char_of = F['phones'], F['char_of']; token = np.asarray(F['token']); n = len(phones)
            v = dict(style=F['style'], style_mask=torch.tensor([bool(description)], device=dev),
                     spk=emb if emb is not None else torch.zeros(1, 192, device=dev), spk_mask=torch.tensor([emb is not None], device=dev))
            syl_of = [(a, 0) for a, _ in char_of]; dur = np.concatenate([[0], F['dur']]).astype(np.int64); pause = np.zeros(n + 1, np.int64); f = dict(words=[], prefix_token=F['prefix_token'])
        else:
            tls = [(sp['a'], sp['b'], sp['tl']) for sp in ctl['spans'] if sp.get('tl')] if self.tl_ok else []
            if self.tl_tag:                                    # Taiwanese speech through the phone path
                f = self.tl_frontend(text, ctl)
            elif tls:                                          # a Mandarin / English sentence with Tâi-lô stretches: their words are replaced by Tâi-lô phones
                f = self.tl_splice(text, ctl, tls)
            else:
                f = self.frontend(self.zh_text(text), [[s['a'], s['b'], s['pron']] for s in ctl['spans'] if s.get('pron')])
            lm_text = f.get('lm_text', text)                       # forced readings: the prompt shows a character that is normally read that way
            iu = self.render_ids([{'role': 'user', 'content': lm_text}]); ids, shift = iu, 0
            assert len(iu) == f['n_tokens']
            tag = self.tl_tag or ''; tsh = 0                    # a tagged text (phone path): the prompt is tag + text as in the training table, the front end's token numbers move past the tag
            if tag:
                it = self.render_ids([{'role': 'user', 'content': tag + lm_text}]); tsh = len(it) - len(iu); first = min(w['token'] for w in f['words'])
                assert it[first + tsh:] == iu[first:], 'the tag changes the tokens of the text'
                iu = it; ids = it
            if description:
                ids = self.render_ids([{'role': 'system', 'content': description}, {'role': 'user', 'content': tag + lm_text}]); shift = len(ids) - len(iu)
                assert ids[shift + 1:] == iu[1:]
            shift_tok = shift + tsh
            hs = self.states(ids)
            style = self.style(description, hs, shift) if description else torch.zeros(1, 2, 1536, device=dev)
            v = dict(style=style, style_mask=torch.tensor([bool(description)], device=dev),
                     spk=emb if emb is not None else torch.zeros(1, 192, device=dev), spk_mask=torch.tensor([emb is not None], device=dev))
            phones, token, char_of, syl_of = [], [], [], []
            for w in f['words']:
                a, b = w['span']; chars = [i for i in range(a, b) if SPOKEN.match(text[i])]
                alts, how = self.reader.alts(w['word']) if (self.reader is not None and w.get('lang') == 'en') else (None, None)
                if alts and how in ('extra', 'g2p', 'voted', 'split'):        # not read by the lexicon (or a compound it splits badly)
                    w = dict(w, phones=['en_' + x for x in alts[0]])
                elif self.lex is not None and w.get('lang') == 'en':          # primary lexical stress of English words (english_stress)
                    sp = self.lex.read(w['word'], True)
                    if sp and [re.sub(r'1$', '', x) for x in sp] == [x[3:] for x in w['phones']]:
                        w = dict(w, phones=['en_' + x for x in sp])
                syl = syllabify(w['phones'], self.vowels)
                exact = len(chars) == int(syl.max()) + 1               # one syllable per character: emphasis / timing can address a single character
                for p, s in zip(w['phones'], syl):
                    phones.append(p); token.append(w['token'] + shift_tok); char_of.append((chars[s], chars[s] + 1) if exact else (a, b)); syl_of.append((a, int(s)))
            token = np.array(token); n = len(phones)
            tv = self.tvocab
            tphones = [x if x in tv else self.tl_base.get(x) or unstressed(x) for x in phones]; phones = [x if x in self.vocab and not (self.en_stress == 'timing' and x.startswith('en_') and x != unstressed(x)) else self.tl_base.get(x) or unstressed(x) for x in phones]      # sandhi rows: the plain row where a model has none
            s = sequence(tphones, np.ones(n), token, hs[torch.as_tensor(token, device=dev)].cpu().numpy(), tv)
            b = dict(ids=torch.as_tensor(s['ids'], device=dev)[None], final=torch.as_tensor(s['final'], device=dev)[None],
                     states=torch.as_tensor(s['states'], device=dev)[None], mask=torch.ones(1, len(s['ids']), dtype=torch.bool, device=dev), **v)
            if self.has_tempo:
                b.update(tempo=self.tempo if self.tempo is not None else torch.zeros(1, 2, device=dev), tempo_mask=torch.tensor([self.tempo is not None], device=dev))
            if self.timing_flow:                                       # sampled timing model: one coherent draw of lengths and pauses per (text, seed)
                g = torch.Generator(device=dev).manual_seed(int(getattr(self, 'timing_seed', 0)) * 1000003 + zlib.crc32(text.encode()) % 1000003)
                dur, pause = (x[0].cpu().numpy() for x in self.tm.plan(b, rate=1.0 if self.has_tempo else rate, temperature=self.timing_temperature, generator=g))
            else:
                dur, pause = (x[0].cpu().numpy() for x in self.tm.plan(b, rate=1.0 if self.has_tempo else rate))
            if self.has_tempo:
                dur, pause = self.lock_tempo(s['ids'], dur, pause, rate)
            if self.spread != 1.0 and self.has_tempo:                  # after the tempo is fixed; the time spent on phones stays the same
                ix = np.arange(1, len(dur)); mu = self.tmu[np.asarray(s['ids'])[ix]]; r = np.log(np.maximum(dur[ix], 1.0)) - mu
                x = np.exp(mu + r.mean() + self.spread * (r - r.mean())); dur = dur.copy(); dur[ix] = np.clip(np.round(x * dur[ix].sum() / x.sum()), 2, 80)
            if getattr(self, 'en_onset', 1.0) != 1.0:               # experiment (analysis-weak/timing_draws.py): the first phone of every English stretch x en_onset
                dur = dur.copy()
                for k in range(n):
                    if phones[k].startswith('en_') and (k == 0 or not phones[k - 1].startswith('en_')):
                        dur[k + 1] = max(3, int(round(dur[k + 1] * self.en_onset)))
            if self.pauses == 'punct':                                 # a pause at every punctuation mark inside the text, none anywhere else
                pause = pause.copy()
                for k in range(n - 1):
                    marks = PUNCT.findall(text[char_of[k][1]:char_of[k + 1][0]]) if char_of[k] != char_of[k + 1] else []
                    if not marks:
                        pause[k + 1] = 0
                    elif pause[k + 1] <= 0:
                        pause[k + 1] = max(3, round(PUNCT_PAUSE.get(marks[-1], PUNCT_STOP) / rate))
            if self.en_pauses != 'keep':
                en = [x.startswith('en_') for x in phones]
                for k in range(n - 1):                                 # pause[k + 1] = the pause after phone k
                    if pause[k + 1] > 0 and (en[k] or en[k + 1]) and char_of[k] != char_of[k + 1] and not PUNCT.search(text[char_of[k][1]:char_of[k + 1][0]]):
                        pause[k + 1] = 0 if self.en_pauses == 'trim' else min(int(pause[k + 1]), self.en_pauses)
        spans = []
        for sp in ctl['spans']:
            idx = [k for k, (ca, cb) in enumerate(char_of) if ca < sp['b'] and cb > sp['a']]
            if idx and (sp.get('dur') or sp.get('rate') or sp.get('emph')):
                spans.append(dict(idx=idx, dur=sp.get('dur'), rate=sp.get('rate'), emph=sp.get('emph', 0), a=sp['a'], b=sp['b']))
        pauses = [(max([k for k, (ca, cb) in enumerate(char_of) if cb <= pos], default=-1), round(sec * 100)) for pos, sec in ctl['pauses']]
        if ctl.get('lead') is not None and not any(k == -1 for k, _ in pauses):
            pauses.append((-1, ctl['lead']))               # a chunk that starts at a cue: the speech begins right away
        punct = [k + 1 < n and char_of[k] != char_of[k + 1] and bool(PUNCT.search(text[char_of[k][1]:char_of[k + 1][0]])) for k in range(n)]
        tail = self.end_ticks()
        d, p, stress, rep = plan_chunk(phones, char_of, dur[1:], pause, [self.elasticity.get(x, 1.0) for x in phones], spans, pauses, punct, total, fit, tail=tail)
        if self.auto_prominence > 0 and self.has_stress and not stress.any() and not nan:
            stress = self.prominence(phones, syl_of, d)
        if nan and not self.nan_stress:                        # an emphasised stretch is only lengthened: the stress input was never trained on unit rows
            stress = np.zeros_like(stress)
        if (d.sum() + p.sum()) % 2:
            p[-1] += 1
        fade = end_fade_ticks(p[n], tail, total, any(k == n - 1 for k, _ in pauses)) * 160      # END_FADE, in samples
        info = dict(text=text, ticks=int(d.sum() + p.sum()), natural_ticks=int(dur.sum() + pause.sum()), phones=n, pauses=int((p > 0).sum()), lead_ticks=int(p[0]), fade=fade,
                    infeasible=rep['infeasible'], forced=[w['word'] for w in f['words'] if w.get('forced')], lm_text=lm_text)
        if nan:
            info.update(language='nan-TW', aligned=F['aligned'])
        info['seconds'] = info['ticks'] / 100
        if plan_only:
            return info, None, None, None
        units, tk, uc = [], [], []                              # uc: the character each unit belongs to (-1 = silence)
        if p[0]:
            units.append((SIL, int(p[0]), 0)); tk.append(f['prefix_token'] + shift); uc.append(-1)
        for k in range(n):
            units.append((phones[k], int(d[k]), int(stress[k]) if self.has_stress else 0)); tk.append(int(token[k])); uc.append(char_of[k][0])
            if p[k + 1]:
                units.append((SIL, int(p[k + 1]), 0)); tk.append(int(token[k])); uc.append(-1)
        if self.anchor:
            from anchor import anchor_lengths
            units = [(u[0], int(x), u[2]) for u, x in zip(units, anchor_lengths([u[0] for u in units], [u[1] for u in units], tk, self.vowels, self.anchor != 'zh'))]
        rb = dict(controls(units, self.vocab, dev), barbet_states=hs[torch.as_tensor(tk, device=dev)][None], **v)
        cond = conditions_v2(self.system, rb)
        un = conditions_v2(self.system, dict(rb, style_mask=torch.tensor([False], device=dev), spk_mask=torch.tensor([False], device=dev)))
        un = replace(un, hard=torch.zeros_like(un.hard), context=torch.zeros_like(un.context))
        if self.rec is not None:
            from model_v6 import with_rec
            cond = with_rec(cond, *self.rec)
        tg = getattr(self, 'tail_guidance', None)
        if tg is not None:                                      # TAIL_GUIDANCE: [1,T,1], how far each latent frame moves to the tail guidance
            w = tail_weights(units, rb['latent_mask'].shape[1], tg[1])
            rb['tail_w'] = torch.as_tensor(w, device=dev, dtype=cond.hard.dtype)[None, :, None]; info['tail_frames'] = int((w > 0).sum())
        info['units'] = [(u[0], u[1], u[2], c) for u, c in zip(units, uc)]; info['skip'] = 0
        if prefix is not None and self.has_known and prefix['latent'].shape[1] >= 2:
            lat = prefix['latent']; K = lat.shape[1] - lat.shape[1] % 2; lat = lat[:, -K:].to(cond.hard.dtype); T = cond.hard.shape[1]
            front = lambda x, p=None: torch.cat([x.new_zeros(1, K, x.shape[-1]) if p is None else p[:, -K:].to(x.dtype), x], 1)
            known = torch.cat([lat, lat.new_zeros(1, T, lat.shape[-1])], 1)
            km = torch.cat([torch.ones(1, K, dtype=torch.bool, device=dev), torch.zeros(1, T, dtype=torch.bool, device=dev)], 1)
            cond = replace(cond, hard=front(cond.hard, prefix.get('hard')), context=front(cond.context, prefix.get('context')), known=known, known_mask=km)
            un = replace(un, hard=front(un.hard), context=front(un.context), known=known, known_mask=km)       # guidance keeps the prefix
            rb = dict(rb, latent_mask=torch.ones(1, K + T, dtype=torch.bool, device=dev)); info['skip'] = K
            if 'tail_w' in rb:                                  # the prefix frames keep cfg
                rb['tail_w'] = front(rb['tail_w'])
        return info, rb, cond, un

    @torch.inference_mode()
    def chunk(self, text, description=None, emb=None, seed=0, steps=STEPS, cfg=CFG, rate=1.0, ctl=None, total=None, fit='fill', plan_only=False, prefix=None):
        """chunk_once, or for Taiwanese with nan_verify = N: generate, let Breeze-ASR-26 listen, retry with another sampled reading (same timing
        plan) until one is within 0.1 character error rate of the text or N are made; the nearest is returned (info: heard, cer, tried)."""
        tls = [sp['tl'] for sp in sorted((ctl or {}).get('spans', []), key=lambda sp: sp['a']) if sp.get('tl')]
        if not plan_only and self.nan_mode and self.nan_verify and tls:      # Tâi-lô stretches: the Taigi recogniser listens, the candidate nearest to the requested syllables is kept
            sys.path.insert(0, str(HERE.parent / 'nan'))
            from tailo import Hearer, window
            from tailo_text import parse as tl_parse
            if getattr(self, '_tl_hear', None) is None:
                self._tl_hear = Hearer(self.dev)
            want = [tl_parse(r) for r in tls]; best = None
            for j in range(self.nan_verify):
                self._nan_attempt = j
                try:
                    y, info = self.chunk_once(text, description, emb, seed + j, steps, cfg, rate, ctl, total, fit, False, prefix)
                finally:
                    self._nan_attempt = 0
                heard = self._tl_hear(y); e = [window(w, heard) for w in want]; n = sum(len(w) for w in want)
                x = sum(q[1] * len(w) for q, w in zip(e, want)) / n + 0.25 * sum(q[0] * len(w) for q, w in zip(e, want)) / n      # syllables first, tones as the tie-break
                info.update(heard_tailo=' '.join(heard), tl_error=round(sum(q[1] * len(w) for q, w in zip(e, want)) / n, 3), candidate=j)
                if best is None or x < best[2]:
                    best = (y, info, x)
                if x <= 0.1:
                    break
            best[1]['tried'] = j + 1
            return best[0], best[1]
        if plan_only or not (self.nan_mode and self.nan_verify and self.nan_base == 'nan'):
            return self.chunk_once(text, description, emb, seed, steps, cfg, rate, ctl, total, fit, plan_only, prefix)
        sys.path.insert(0, str(HERE.parent / 'calib'))
        from calibrate_v3 import cer, key_map
        best = None; key = key_map(text)[0]
        for j in range(self.nan_verify):
            self._nan_attempt = j
            try:
                y, info = self.chunk_once(text, description, emb, seed + j, steps, cfg, rate, ctl, total, fit, False, prefix)
            finally:
                self._nan_attempt = 0
            heard = self.nan_tts().hear([y])[0]; x = float(cer(key, key_map(heard)[0])) if key else 0.0; info.update(heard=heard, cer=round(x, 3), candidate=j)
            if best is None or x < best[2]:
                best = (y, info, x)
            if x <= 0.1:
                break
        best[1]['tried'] = j + 1
        return best[0], best[1]

    def guide(self, g, w):
        """the guidance of one Euler step: the number g, or with tail weights w [1,T,1] (TAIL_GUIDANCE) one value per frame,
        g + (min(tail scale, g) - g) * w"""
        tg = getattr(self, 'tail_guidance', None)
        if w is None or tg is None or min(tg[0], g) == g:
            return g
        return g + (min(tg[0], g) - g) * w

    def start(self, cond, valid, seed):
        """the starting noise of the flow [1,T,32], scaled by self.noise (< 1: nearer to the mean rendering of the phones)"""
        return self.noise * torch.randn((*valid.shape, self.system.flow.latent_dim), device=self.dev, dtype=cond.hard.dtype, generator=torch.Generator(device=self.dev).manual_seed(seed)) * valid[..., None]

    def sample_scaled(self, cond, valid, steps, guidance, uncond, z, w=None):
        """model_v2.sample from the starting noise z, with the guidance lowered on the frames w marks (TAIL_GUIDANCE); w None gives
        exactly model_v2.sample"""
        flow = self.system.flow
        for k in range(steps):
            t = z.new_full((len(z),), k / steps); v = flow(z, t, cond, valid); g = self.guide(guidance_at(guidance, k, steps), w)
            if torch.is_tensor(g) or g != 1.0:
                u = flow(z, t, uncond, valid); v = u + g * (v - u)
            z = (z + v / steps) * valid[..., None]
        return z

    def render(self, z0, info, rb, cond, un, steps, cfg, prefix=None):
        """starting noise -> (waveform of the chunk, its latent [1,T,32])"""
        valid = rb['latent_mask']; w = rb.get('tail_w'); K = info['skip']
        if self.flow_mlx is not None:
            g = self.guide(cfg, w) if isinstance(cfg, numbers.Real) else [self.guide(guidance_at(cfg, k, steps), w) for k in range(steps)]
            z = self.flow_mlx.sample(cond, un, valid, steps, g, z0).to(self.dev)
        elif fast_flow.supported(self.system.flow) and isinstance(cfg, numbers.Real):      # a cfg schedule: the sampler below
            z = fast_flow.sample(self.system.flow, cond, un, valid, steps, self.guide(cfg, w), z0, self.flow_dtype)      # TAIL_GUIDANCE: one value per frame
        else:
            z = self.sample_scaled(cond, valid, steps, cfg, un, z0, w).float()
        if K:                                                   # decode with the real prefix as left context: the waveform continues it
            z = z[:, K:]; ctxt = prefix['latent'][:, -min(K, DEC_CONTEXT):].float()
            y = self.decode(torch.cat([ctxt, z], 1))[ctxt.shape[1] * 320:].cpu().numpy()
        else:
            y = self.decode(z).cpu().numpy()
        want = info['ticks'] * 160
        return np.clip(fade_end(np.pad(y, (0, max(0, want - len(y))))[:want], 0, want, info.get('fade', 0)), -1, 1), z

    @torch.inference_mode()
    def chunk_once(self, text, description=None, emb=None, seed=0, steps=STEPS, cfg=CFG, rate=1.0, ctl=None, total=None, fit='fill', plan_only=False, prefix=None):
        """one chunk.  ctl = dict(spans=[dict(a, b, dur, rate, emph, pron)], pauses=[(position, seconds)]) in chunk coordinates;
        total = ticks (10 ms, even) the chunk has to take; prefix = latent to continue from (see _prepare).
        -> (waveform, info); info['latent'] = the generated latent [1,T,32]; plan_only: (None, info) without rendering"""
        info, rb, cond, un = self._prepare(text, description, emb, rate, ctl, total, fit, plan_only, prefix)
        if plan_only:
            return None, info
        z0 = self.start(cond, rb['latent_mask'], seed); y, z = self.render(z0, info, rb, cond, un, steps, cfg, prefix)
        if self.pitch_retries:                                  # PITCH_RETRIES
            found = pitch_breaks(y); info['pitch_breaks'] = [len(found)]
            for j in range(1, self.pitch_retries + 1):
                if not found:
                    break
                fresh = self.start(cond, rb['latent_mask'], seed + 104729 * j); new = z0.clone()
                for x, _ in found:
                    f = info['skip'] + x // 320; a, b = max(info['skip'], f - PITCH_BEFORE), f + PITCH_AFTER; new[:, a:b] = fresh[:, a:b]
                y2, z2 = self.render(new, info, rb, cond, un, steps, cfg, prefix); again = pitch_breaks(y2); info['pitch_breaks'].append(len(again))
                if severity(again) < severity(found):
                    y, z, z0, found = y2, z2, new, again
        if self.pitch_speed:                                    # PITCH_SPEED
            y, changed = pitch_glide.limit(y, self.pitch_speed); y = np.clip(y, -1, 1); info['pitch_slowed'] = [(round(a / 16000, 3), size) for a, _, size in changed]
        info['tail'] = dict(latent=z[:, -PREFIX_FRAMES:], hard=cond.hard[:, -min(PREFIX_FRAMES, z.shape[1]):], context=cond.context[:, -min(PREFIX_FRAMES, z.shape[1]):])
        return y, info

    @torch.inference_mode()
    def encode_prompt(self, reference, seconds=3.0):
        """the last `seconds` of a recording as a latent prefix [1,K,32] (K <= 150: the flow sees 3.9 s back)"""
        y, sr = sf.read(reference, dtype='float32', always_2d=True) if isinstance(reference, (str, Path)) else (np.asarray(reference[0], np.float32).reshape(-1, 1), reference[1])
        y = y.mean(1); y = soxr.resample(y, sr, 16000) if sr != 16000 else y
        y = y[-int(seconds * 16000):]; y = y[len(y) % 640:]
        return dict(latent=self.sem.encode(torch.from_numpy(np.ascontiguousarray(y))[None].to(self.dev)).float())

    @torch.inference_mode()
    def chunk_stream(self, text, description=None, emb=None, seed=0, steps=STEPS, cfg=CFG, rate=1.0, ctl=None, total=None, fit='fill', block=10, first_block=None, prefix=None):
        """Generator over audio blocks of one chunk, same audio as chunk() (up to float rounding, and up to PITCH_RETRIES) but produced
        incrementally.

        The flow is causal with a finite receptive field R (and pairs frames 2i, 2i+1), so the Euler trajectory of a new block of
        frames only needs the trajectory states of the previous R frames at every step: those are cached and the flow is evaluated
        on [block start - R, block end).  The noise of the whole chunk is drawn first (its length is known from the timing plan),
        which makes the result identical to the one-shot sampler.  The decoder is causal with 2 latent frames of look-ahead
        (iSTFT overlap): a block is decoded with DEC_CONTEXT frames of left context and its last 2 frames are held back.
        Yields (float32 waveform block, info) -- info only with the first block."""
        info, rb, cond, un = self._prepare(text, description, emb, rate, ctl, total, fit, prefix=prefix)
        flow, dev = self.system.flow, self.dev; T = rb['latent_mask'].shape[1]; R = flow.receptive_field_frames + flow.receptive_field_frames % 2
        vel = flow if self.flow_mlx is None else self.flow_mlx  # the velocity field (same call on both backends)
        z0 = self.start(cond, rb['latent_mask'], seed)
        cache = [z0[:, :0] for _ in range(steps)]; done = z0[:, :0]; emitted = 0; a = 0; first = True; K = info['skip']; heard = np.zeros(0, np.float32); info['pitch_breaks'] = [0, 0]
        check = bool(self.pitch_retries or self.pitch_speed); slowed = pitch_glide.Stream(self.pitch_speed) if self.pitch_speed else None; sent = 0; info['pitch_slowed'] = []
        w = rb.get('tail_w'); part = lambda a, b: None if w is None else w[:, a:b]
        if K:                                                   # run the prefix frames through the trajectory once (nothing is emitted for them)
            c, u = cond.slice(0, K), un.slice(0, K); zk = z0[:, :K]
            for k in range(steps):
                t = zk.new_full((1,), k / steps); v = vel(zk, t, c, None); g = self.guide(guidance_at(cfg, k, steps), part(0, K))
                if torch.is_tensor(g) or g != 1.0:
                    vu = vel(zk, t, u, None); v = vu + g * (v - vu)
                cache[k] = zk[:, -R:]; zk = zk + v / steps
            done = prefix['latent'][:, -K:].float().to(z0.dtype); emitted = a = K     # the decoder context is the real prefix, not the regenerated one
        while a < T:
            n = (first_block or block) if a == K else block
            b = min(T, a + n + n % 2); left = max(0, a - R); left -= left % 2; e = min(T, b + PITCH_AHEAD) if check else b
            c, u = cond.slice(left, e), un.slice(left, e); start = z0[:, a:e]; upto = b if b == T else b - DEC_LOOKAHEAD; dl = max(0, emitted - DEC_CONTEXT); best = None
            for j in range(self.pitch_retries + 1):             # PITCH_RETRIES, block by block: what was sent stays, only the noise of this block can be drawn again
                zk = start; states = []
                for k in range(steps):
                    x = torch.cat([cache[k][:, cache[k].shape[1] - (a - left):], zk], 1); t = x.new_full((1,), k / steps)
                    v = vel(x, t, c, None); g = self.guide(guidance_at(cfg, k, steps), part(left, e))
                    if torch.is_tensor(g) or g != 1.0:
                        vu = vel(x, t, u, None); v = vu + g * (v - vu)
                    states.append(zk); zk = zk + v[:, a - left:] / steps
                lat = torch.cat([done[:, dl:], zk], 1).float()
                y = (self.decode(lat) if b == T or check else self.sem.decode(lat)[0].float())[(emitted - dl) * 320:].cpu().numpy() if upto > emitted else heard[:0]      # decode(): without its padding the open end is up to 30 times too loud and the check takes the rest for silence
                found = [(f, size) for f, size in ((emitted + (x - len(heard)) // 320, size) for x, size in pitch_breaks(np.concatenate([heard, y]))) if a - 1 <= f < b] if self.pitch_retries and len(y) else []
                if j == 0:
                    info['pitch_breaks'][0] += len(found)
                if best is None or severity(found) < severity(best[0]):
                    best = found, zk, states, y, start
                if not best[0] or j == self.pitch_retries:
                    break
                fresh = self.start(cond, rb['latent_mask'], seed + 104729 * (j + 1))[:, a:e]; start = best[4].clone()
                for f, _ in best[0]:
                    start[:, max(0, f - a - PITCH_BEFORE):f - a + PITCH_AFTER] = fresh[:, max(0, f - a - PITCH_BEFORE):f - a + PITCH_AFTER]
            found, zk, states, y, start = best; info['pitch_breaks'][1] += len(found); z0[:, a:e] = start
            cache = [torch.cat([p, q[:, :b - a]], 1)[:, -R:] for p, q in zip(cache, states)]; done = torch.cat([done, zk[:, :b - a]], 1)
            if upto > emitted:
                y, ahead = y[:(upto - emitted) * 320], y[(upto - emitted) * 320:]; heard = np.concatenate([heard, y])[-PITCH_CONTEXT:]; emitted = upto
                if slowed is not None:                          # PITCH_SPEED: a stretch that is slowed down over the end of this block leaves with the next one
                    y, changed = slowed.push(y, ahead, b == T); info['pitch_slowed'] += [(round((sent + a) / 16000, 3), size) for a, _, size in changed]
                y = fade_end(y, sent, info['ticks'] * 160, info.get('fade', 0)); sent += len(y)      # END_FADE at the same samples as chunk_once
                if len(y):
                    yield np.clip(y, -1, 1), (info if first else None)
                    first = False
            a = b
        info['tail'] = dict(latent=done[:, K:].float()[:, -PREFIX_FRAMES:], hard=cond.hard[:, -min(PREFIX_FRAMES, T - K):], context=cond.context[:, -min(PREFIX_FRAMES, T - K):])

    def _layout(self, text, description, reference, seed, steps, cfg, rate, max_chars, no_reference, voice, duration, fit, natural=True):
        """markup -> chunks with their annotations and time windows, the speaker embedding, the segments of the time line"""
        tw = self.nan_mode and self.nan_base == 'nan'      # a `[台語]` text (not a Mandarin sentence with Tâi-lô stretches)
        rewrite = (lambda t: self.nan_numerals(t)) if tw else (self.split_compounds if self.split_words else None)
        P = parse(text, self.english, rewrite, self.number_reader()); max_chars = min(max_chars, 30) if tw else max_chars      # the text -> units model saw pieces of up to 12 s
        hard = [a[0] for a in P.anchors] + ([m.end() for m in re.finditer(r'[。！？!?]+', P.text)] if tw else [])     # Taiwanese: one sentence per chunk
        hard = [h for h in hard if not any(sp['a'] < h < sp['b'] for sp in P.spans if sp.get('tl'))]      # a Tâi-lô stretch is one piece even across its own punctuation
        cuts = split_spans(P.text, max_chars, hard, [(s['a'], s['b']) for s in P.spans if s['dur'] or s['pron'] or s.get('say') or s.get('tl')])
        if not cuts:
            raise Unsupported('no speakable text')
        def local(a, b):                                       # annotations of one chunk in its own coordinates
            return dict(spans=[dict(s, a=max(s['a'], a) - a, b=min(s['b'], b) - a) for s in P.spans if s['a'] < b and s['b'] > a],
                        pauses=[(pos - a, sec) for pos, sec in P.pauses if a < pos <= b or (pos == a == 0)])
        chunks = [dict(text=P.text[a:b], ctl=local(a, b), a=a, b=b) for a, b in cuts]
        source = 'reference' if reference is not None else 'saved' if voice is not None else no_reference
        if source == 'prior' and self.prior is None:
            if self.default_voice is None:
                raise ValueError('no voice prior loaded')
            source, voice = 'default', self.default_voice      # small bundle
        if source == 'reference':
            emb = self.embed(reference)
        elif source in ('saved', 'default'):
            emb = torch.as_tensor(np.asarray(voice, np.float32)).reshape(1, 192).to(self.dev)
        elif source == 'prior':
            emb = self.sample_voice(description, seed)
        elif source == 'anchor':
            saved = self.tail_guidance, getattr(self, 'end_pause', END_PAUSE), getattr(self, 'end_pause_nan', END_PAUSE_NAN), self.pitch_retries, self.pitch_speed
            self.tail_guidance = self.end_pause = self.end_pause_nan = None; self.pitch_retries = self.pitch_speed = 0      # the anchor only picks the voice: rendered with cfg everywhere and the
            try:                                                   # planned end, as before; TAIL_GUIDANCE and END_PAUSE became defaults, so a seed keeps its voice
                # rate 1: the embedding carries the tempo of the anchor and the timing model follows it, so `rate` would count twice
                y, _ = self.chunk(chunks[0]['text'], description, None, seed, steps, cfg, 1.0, chunks[0]['ctl'])
            finally:
                self.tail_guidance, self.end_pause, self.end_pause_nan, self.pitch_retries, self.pitch_speed = saved
            emb = torch.from_numpy(self.cam(y))[None].to(self.dev)
        else:
            emb = None
        # ---- time line: segments = runs of chunks that share a window (a cue, or the whole text when `duration` is given)
        cues = sorted(P.anchors); segs = []
        for j, (pos, start, end) in enumerate(cues):
            nxt = cues[j + 1][1] if j + 1 < len(cues) else duration
            segs.append(dict(pos=pos, start=start, window=(end if end is not None else nxt) and ((end if end is not None else nxt) - start)))
        if not cues or cues[0][0] > chunks[0]['a']:
            segs.insert(0, dict(pos=0, start=0.0 if (duration is not None or cues) else None,
                                window=(cues[0][1] if cues else duration), fill=not cues and duration is not None))
        for c in chunks:
            c['seg'] = max(j for j, s in enumerate(segs) if s['pos'] <= c['a'])
            if natural or cues or duration is not None:        # the natural length of every chunk is only needed to fill time windows
                c['natural'] = self._prepare(c['text'], description, emb, rate, c['ctl'], plan_only=True)[0]['ticks']
        for j, s in enumerate(segs):
            mine = [c for c in chunks if c['seg'] == j]; nat = sum(c.get('natural', 0) for c in mine); s['natural'] = nat / 100
            if not mine or s['window'] is None:
                continue
            w = int(round(s['window'] * 100)); mode = 'fill' if s.get('fill') and fit == 'auto' else fit
            if not (nat > w or mode == 'fill' or (mode == 'auto' and nat >= 0.8 * w)):
                continue                                       # natural speed, silence up to the end of the window
            left = w - w % 2
            for k, c in enumerate(mine):
                c['total'] = left if k == len(mine) - 1 else int(round(w * c['natural'] / nat / 2)) * 2
                left -= c['total']
        for k, c in enumerate(chunks):
            s = segs[c['seg']]; c['first'] = k == 0 or chunks[k - 1]['seg'] != c['seg']
            c['ctl'] = dict(c['ctl'], lead=3 if c['first'] and s['start'] is not None and (cues or duration is None) else None)
        return chunks, segs, emb, source

    def _prefix(self, k, c, chunks, prev, cursor, segs, continuity, prompt):
        """what chunk k continues from: the tail of the previous chunk when it follows it without a gap, the reference prompt for the first"""
        if not self.has_known:
            return None
        if k == 0:
            return prompt
        s = segs[c['seg']]; gap = c['first'] and s['start'] is not None and int(round(s['start'] * 16000)) > cursor
        return prev if continuity and prev is not None and not gap else None

    def synth(self, text, description=None, reference=None, seed=0, steps=None, cfg=CFG, rate=1.0, max_chars=60, no_reference='anchor', voice=None,
              duration=None, fit='auto', continuity=False, prompt=False, embedding=True, tempo=None):
        """embedding=False: the reference is used as acoustic prompt only (no speaker embedding; evaluation of the prompt alone).
        continuity: every chunk continues acoustically from the end of the previous one (needs a renderer trained for it, v4d);
        prompt: the first chunk also continues from the end of the reference recording (acoustic prompt, on top of its embedding).
        steps: Euler steps of the flow; None = Engine.steps (STEPS, or the setting of a small bundle)."""
        steps = self.steps if steps is None else steps
        if text.lstrip().startswith(NAN_TAG) and self.tl_ok and self.tl_tag is None:      # Taiwanese through the PHONE path: text -> Tâi-lô -> phones with tones, the ordinary timing model and renderer
            place, description = self.place_accent(description)            # '臺北腔' in the description: that place's readings (nan/accent_region.py)
            self.tl_tag = NAN_TAG; self.tl_place = place; rec0, self.rec = self.rec, None          # the Taiwanese rows carry no recording condition
            tg0, self.tail_guidance = self.tail_guidance, self.tail_guidance_nan
            try:
                body = self.tw_text(text.lstrip()[len(NAN_TAG):]); y, info = self.synth(body, description, reference, seed, steps, cfg, rate, max_chars, no_reference, voice, duration, fit, continuity, prompt, embedding, tempo)
                return y, dict(info, tw_text=body, **(dict(place=place, description=description) if place else {}))
            finally:
                self.tl_tag = None; self.tl_place = None; self.rec = rec0; self.tail_guidance = tg0
        if text.lstrip().startswith(NAN_TAG) and not self.nan_mode and self.tl_tag is None:      # Taiwanese, UNIT path (renderers without the Tâi-lô rows): the unit front end (_prepare)
            self.nan_tts(); self.nan_mode = True; tg0, self.tail_guidance = self.tail_guidance, self.tail_guidance_nan
            try:
                return self.synth(text.lstrip()[len(NAN_TAG):], description, reference, seed, steps, cfg, rate, max_chars,
                                  'prior' if no_reference == 'anchor' and self.prior is not None else no_reference, voice, duration, fit, continuity, prompt, embedding, tempo)
            finally:
                self.nan_mode = False; self.tail_guidance = tg0
        if TL_MARK.search(text) and not self.nan_mode and not self.tl_ok:               # a Mandarin sentence with Tâi-lô stretches: the unit front end with Mandarin phones for the plain text
            self.nan_tts(); self.nan_mode = True; self.nan_base = 'zh'
            try:
                return self.synth(text, description, reference, seed, steps, cfg, rate, max_chars, no_reference, voice, duration, fit, continuity, prompt, embedding, tempo)
            finally:
                self.nan_mode = False; self.nan_base = 'nan'
        self.set_tempo(tempo, reference)
        chunks, segs, emb, source = self._layout(text, description, reference if embedding else None, seed, steps, cfg, rate, max_chars,
                                                 no_reference if embedding else 'none', voice, duration, fit)
        out = np.zeros(0, np.float32); info = []; cursor = 0; prev = None
        pr = self.encode_prompt(reference) if (prompt and reference is not None and self.has_known) else None
        for k, c in enumerate(chunks):
            s = segs[c['seg']]
            y, i = self.chunk(c['text'], description, emb, seed + 7919 * k, steps, cfg, rate, c['ctl'], c.get('total'), 'fill',
                              prefix=self._prefix(k, c, chunks, prev, cursor, segs, continuity, pr))
            prev = i.pop('tail')
            if c['first'] and s['start'] is not None:
                at = int(round(s['start'] * 16000)); i['late_seconds'] = max(0, cursor - at) / 16000
                cursor = max(cursor, at)
            if cursor > len(out):
                out = np.pad(out, (0, cursor - len(out)))
            out = np.concatenate([out[:cursor], y]); i['start_seconds'] = cursor / 16000; cursor += len(y)
            if not getattr(self, 'keep_units', False):          # eng.keep_units = True: every chunk keeps its (symbol, ticks, stress, character) list
                i.pop('units', None)
            info.append(i)
        if duration is not None:
            want = int(round(duration * 16000))
            out = np.pad(out, (0, max(0, want - len(out))))[:max(want, cursor) if cursor > want else want]
        return out, dict(chunks=info, seconds=len(out) / 16000, voice_source=source, voice=None if emb is None else emb[0].cpu().numpy(),
                         segments=[dict(start=s['start'], window=s['window'], natural=s['natural']) for s in segs],
                         overflow_seconds=max(0.0, (cursor - int(round(duration * 16000))) / 16000) if duration is not None else 0.0)

    def synth_stream(self, text, description=None, reference=None, seed=0, steps=None, cfg=CFG, rate=1.0, max_chars=60, no_reference='prior', voice=None,
                     duration=None, fit='auto', block=10, continuity=False, prompt=False, tempo=None):
        """Generator of float32 audio blocks; concatenated they are the output of synth() (same plan, same noise), except where a
        pitch break is repaired (PITCH_RETRIES): synth() can draw the noise on both sides of it again, a stream only that of the block.
        Silence between cues is yielded as it becomes due.  The default voice without a reference is the voice prior, because
        self-anchoring has to render the whole first chunk before the first sample can be sent."""
        steps = self.steps if steps is None else steps
        if text.lstrip().startswith(NAN_TAG) and self.tl_ok and self.tl_tag is None:      # Taiwanese through the PHONE path, as in synth()
            place, description = self.place_accent(description)
            self.tl_tag = NAN_TAG; self.tl_place = place; rec0, self.rec = self.rec, None
            tg0, self.tail_guidance = self.tail_guidance, self.tail_guidance_nan
            try:
                yield from self.synth_stream(self.tw_text(text.lstrip()[len(NAN_TAG):]), description, reference, seed, steps, cfg, rate, max_chars, no_reference, voice, duration, fit, block, continuity, prompt, tempo)
            finally:
                self.tl_tag = None; self.tl_place = None; self.rec = rec0; self.tail_guidance = tg0
            return
        if text.lstrip().startswith(NAN_TAG) and not self.nan_mode and self.tl_tag is None:      # Taiwanese, UNIT path (renderers without the Tâi-lô rows)
            self.nan_tts(); self.nan_mode = True; tg0, self.tail_guidance = self.tail_guidance, self.tail_guidance_nan
            try:
                yield from self.synth_stream(text.lstrip()[len(NAN_TAG):], description, reference, seed, steps, cfg, rate, max_chars, no_reference, voice, duration, fit, block, continuity, prompt, tempo)
            finally:
                self.nan_mode = False; self.tail_guidance = tg0
            return
        if TL_MARK.search(text) and not self.nan_mode and not self.tl_ok:
            self.nan_tts(); self.nan_mode = True; self.nan_base = 'zh'
            try:
                yield from self.synth_stream(text, description, reference, seed, steps, cfg, rate, max_chars, no_reference, voice, duration, fit, block, continuity, prompt, tempo)
            finally:
                self.nan_mode = False; self.nan_base = 'nan'
            return
        self.set_tempo(tempo, reference)
        chunks, segs, emb, source = self._layout(text, description, reference, seed, steps, cfg, rate, max_chars, no_reference, voice, duration, fit, natural=False)
        cursor = 0; prev = None; pr = self.encode_prompt(reference) if (prompt and reference is not None and self.has_known) else None
        for k, c in enumerate(chunks):
            s = segs[c['seg']]; prefix = self._prefix(k, c, chunks, prev, cursor, segs, continuity, pr)
            if c['first'] and s['start'] is not None and int(round(s['start'] * 16000)) > cursor:
                gap = int(round(s['start'] * 16000)) - cursor; cursor += gap
                yield np.zeros(gap, np.float32)
            want = None; got = 0; holder = None
            for y, i in self.chunk_stream(c['text'], description, emb, seed + 7919 * k, steps, cfg, rate, c['ctl'], c.get('total'), 'fill', block, prefix=prefix):
                holder = i if i is not None else holder
                want = i['ticks'] * 160 if i is not None else want
                y = y[:max(0, want - got)]; got += len(y); cursor += len(y)
                yield y
            prev = holder.get('tail')
            if got < want:
                cursor += want - got
                yield np.zeros(want - got, np.float32)
        if duration is not None and int(round(duration * 16000)) > cursor:
            yield np.zeros(int(round(duration * 16000)) - cursor, np.float32)


# Every waveform returned by Engine.synth and Engine.synth_stream carries the BlueMagpie watermark (see watermark.py).
import watermark as _watermark
_watermark.install(Engine)
