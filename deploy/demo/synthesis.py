"""What a visitor of the demo can ask for, and how it becomes one call of the engine.

server.py (tts.openformosa.com) and deploy/space/app.py (the Hugging Face Space) both use this module, so the two demos
have the same features and the same limits. Nothing here writes to disk: a recording is decoded in memory, used for one
job and dropped.

    params = parse_request(meta, Limits())          # the page's JSON -> checked parameters, or Reject
    voices = prepare(engine)                        # the preset voices, made once at start-up
    for kind, value in run(engine, voices, params): # ('audio', 16-bit PCM bytes) one or more times, then ('done', facts)
        ...
"""
from __future__ import annotations

import base64
import binascii
import io
import re
import unicodedata
import wave
from dataclasses import dataclass

SR = 16000
NAN_TAG = '[台語]'
RATE_MIN, RATE_MAX = 0.75, 1.6
STEPS_MIN, STEPS_MAX = 4, 16
CFG_MIN, CFG_MAX = 1.0, 4.0
TEMPO_MAX = 2.0                         # tempo condition: standard deviations from the average of the training speech
DURATION_MIN, DURATION_MAX = 0.5, 60.0  # seconds: exact length of the whole output
MAX_SPAN, MAX_CUE = 10.0, 60.0          # seconds: longest {1.0s} pause or [..]{2.5s} span; latest {@12s} cue
MAX_MARKED = 60.0                       # seconds: all pauses and spans of one text together
REF_MIN, REF_SPEECH = 2.0, 1.0          # seconds: shortest recording, and the least speech in it
STREAM_BLOCK = 20                       # latent frames per streamed block: 0.4 s of audio
FITS = ('auto', 'fill', 'max')
PLACES = ('鹿港', '三峽', '臺北', '宜蘭', '臺南', '高雄', '金門', '馬公', '新竹', '臺中')      # docs/taiwanese.md, Accent by place

# Voices made from a written description. Each preset voice is fixed once at start-up from the same sentence,
# description and seed as the description samples in the release post. No voice belongs to a real person.
PRESETS = [
    {'id': 'bright', 'label': '明亮播報', 'description': '聲音明亮、咬字清楚、播報式語調'},
    {'id': 'lively', 'label': '活潑輕快', 'description': '活潑輕快、語速偏快、帶點笑意'},
    {'id': 'calm', 'label': '嚴肅低沉', 'description': '嚴肅低沉、語速緩慢'},
]
PRESET_TEXT, PRESET_SEED = '歡迎收聽今天的節目。', 2026
# random: drawn from the voice prior by seed. custom: made from the visitor's description. clone: from a recording.
# saved: the 192 numbers of an earlier result, sent back by the page.
VOICES = {p['id'] for p in PRESETS} | {'random', 'custom', 'clone', 'saved'}
NEEDS_CONSENT = {'clone', 'saved'}
WARM_UP = ['出門的時候記得順便把垃圾拿去丟。', '這個 model 的 learning rate 要調小一點。', '臺北 101 一共有 101 層樓。',
           NAN_TAG + '逐家好，今仔日欲來講機器學習。', '我想一想，{1.0s}好吧，[就這樣決定了]{2.5s}。', '[我]{重重}沒有說他偷了我的錢。']
END_PUNCT = tuple('。！？!?，,；;：:、…')
BAD_PARAMS = '參數不正確，請重新整理頁面再試。'
MESSAGES = {
    'markup': '有些字或標記讀不懂。請檢查 [ ] 和 { } 的寫法，或換個說法再試。',
    'oom': '這段太長了，請分成短一點的段落再試。',
    'watermark': '暫停提供合成：浮水印沒有正常加上。我們會盡快修好。',
    'error': '合成時發生錯誤，請再試一次。',
}


@dataclass
class Limits:
    max_chars: int = 200                # characters that are spoken (markup not counted)
    max_raw: int = 600                  # the whole text, markup included
    max_desc: int = 80                  # voice description
    max_ref: float = 15.0               # seconds of recording

    def max_body(self) -> int:
        """Largest request in bytes: the recording as base64 text, plus room for the rest."""
        return int(self.max_ref * SR * 2 * 4 / 3) + 32 * 1024


class Reject(ValueError):
    """A request we refuse, with the message the visitor sees."""


class NoWatermark(RuntimeError):
    """The engine returned audio without the watermark. The caller must stop serving."""


# ---------------------------------------------------------------------------------------------- visitor input
def spoken_length(text: str) -> int:
    """How many characters are spoken: the text without {attributes}, brackets, the [台語] tag and spaces around it."""
    return len(re.sub(r'\{[^{}]*\}|[\[\]]', '', text.removeprefix(NAN_TAG)).strip())


def clean_text(raw, lim: Limits) -> str:
    """Visitor text -> one line for the engine. Control characters out, line breaks become commas."""
    s = ''.join(ch for ch in str(raw) if ch in '\n\r\t' or unicodedata.category(ch)[0] != 'C')
    out = ''
    for line in re.split(r'[\r\n]+', s):
        line = re.sub(r'[ \t]+', ' ', line).strip()
        if not line:
            continue
        if out and not out.endswith(END_PUNCT):
            out += '，'
        out += line
    if not out or not spoken_length(out):
        raise Reject('請先輸入文字。')
    if spoken_length(out) > lim.max_chars:
        raise Reject(f'試用版一次最多 {lim.max_chars} 個字，請分段再試。')
    if len(out) > lim.max_raw:
        raise Reject(f'文字連同標記最多 {lim.max_raw} 個字，請分段再試。')
    marked = 0.
    for m in re.finditer(r'\{([^{}]*)\}', out):
        for t in re.finditer(r'(?<!\S)(@)?(\d+(?:\.\d+)?)(?:-(\d+(?:\.\d+)?))?s(?!\S)', re.sub(r'[,，]', ' ', m.group(1))):
            longest = max(float(x) for x in t.group(2, 3) if x)
            if t.group(1) and longest > MAX_CUE:
                raise Reject(f'時間點標記最多到 {MAX_CUE:g} 秒。')
            if not t.group(1):
                if longest > MAX_SPAN:
                    raise Reject(f'停頓和指定長度最多 {MAX_SPAN:g} 秒。')
                marked += longest
    if marked > MAX_MARKED:
        raise Reject(f'停頓和指定長度加起來最多 {MAX_MARKED:g} 秒。')
    return out


def clean_description(raw, lim: Limits, required: bool) -> str:
    s = ''.join(ch for ch in str(raw or '') if unicodedata.category(ch)[0] != 'C')
    s = re.sub(r'\s+', ' ', re.sub(r'[\[\]{}<>]', '', s)).strip()
    if required and not s:
        raise Reject('請先寫一句聲音描述，例如「聲音溫和、說故事的語氣」。')
    if len(s) > lim.max_desc:
        raise Reject(f'聲音描述最多 {lim.max_desc} 個字。')
    return s


def _b64(raw, limit: int) -> bytes:
    if not isinstance(raw, str) or len(raw) > limit * 4 // 3 + 4:
        raise ValueError('not base64 text, or too long')
    return base64.b64decode(raw, validate=True)


def decode_recording(raw, lim: Limits) -> bytes:
    """base64 of 16 kHz mono 16-bit PCM (the page converts every recording to that) -> the PCM bytes, checked."""
    import numpy as np
    if not raw:
        raise Reject('請先錄一段聲音，或上傳錄音檔。')
    try:
        pcm = _b64(raw, int(lim.max_ref * SR * 2) + 3200)
    except (binascii.Error, ValueError):
        raise Reject(f'讀不懂這段錄音。請重新錄音，或換一個 {lim.max_ref:g} 秒以內的檔案。')
    pcm = pcm[:len(pcm) // 2 * 2]
    if len(pcm) < REF_MIN * SR * 2:
        raise Reject(f'錄音太短了，請至少錄 {REF_MIN:g} 秒。3 到 10 秒最剛好。')
    x = np.frombuffer(pcm, '<i2').astype(np.float32) / 32768.
    x = x - x.mean()
    level = np.sqrt((x[:len(x) // 320 * 320].reshape(-1, 320) ** 2).mean(1))      # one value per 20 ms
    loud = float(np.percentile(level, 95))
    if loud < .003:                                                              # below -50 dB of full scale
        raise Reject('錄音裡幾乎沒有聲音，請靠近麥克風再錄一次。')
    if float((level > max(.002, .05 * loud)).sum()) * .02 < REF_SPEECH:
        raise Reject('錄音裡說話的部分太短了，請多說一兩句再試。')
    return pcm


def decode_voice(raw) -> bytes:
    """base64 of the 192 float32 numbers of a saved voice -> the same, normalised."""
    import numpy as np
    bad = Reject('讀不懂這個聲音檔。請用試用頁下載的 .npy 檔，或重新複製一次。')
    try:
        v = np.frombuffer(_b64(raw, 768), '<f4')
    except (binascii.Error, ValueError):
        raise bad
    if v.shape != (192,) or not np.isfinite(v).all() or not .01 < float(np.linalg.norm(v)) < 1e4:
        raise bad
    return (v / np.linalg.norm(v)).astype('<f4').tobytes()


def _number(meta: dict, key: str, lo: float, hi: float, message: str, default=None, kind=float):
    raw = meta.get(key)
    if raw is None or raw == '':
        return default
    try:
        if isinstance(raw, bool):
            raise ValueError
        x = kind(raw)
    except (TypeError, ValueError, OverflowError):
        raise Reject(BAD_PARAMS)
    if not lo <= x <= hi:                                                        # also refuses NaN
        raise Reject(message)
    return x


def parse_request(meta: dict, lim: Limits) -> dict:
    """The JSON the page sends -> job parameters. Raises Reject."""
    text = clean_text(meta.get('text') or '', lim)
    lang = str(meta.get('lang', 'zh'))
    voice = str(meta.get('voice', PRESETS[0]['id']))
    fit = str(meta.get('fit') or 'auto')
    place = str(meta.get('place') or '')
    if text.startswith(NAN_TAG):
        lang = 'nan'
    if lang not in ('zh', 'nan') or voice not in VOICES or fit not in FITS or (place and place not in PLACES):
        raise Reject(BAD_PARAMS)
    if lang == 'nan' and not text.startswith(NAN_TAG):
        text = NAN_TAG + text
    if voice in NEEDS_CONSENT and meta.get('consent') is not True:
        raise Reject('請先勾選同意：這是你自己的聲音，或你已經取得聲音本人的明確同意。')
    p = {
        'text': text, 'lang': lang, 'voice': voice, 'chars': spoken_length(text),
        'description': clean_description(meta.get('description'), lim, required=voice == 'custom'),
        'place': place if lang == 'nan' else '',
        'seed': _number(meta, 'seed', 0, 2 ** 31 - 1, '種子要是 0 到 2147483647 之間的整數。', 0, int),
        'rate': round(_number(meta, 'rate', RATE_MIN, RATE_MAX, f'語速要在 {RATE_MIN:g} 到 {RATE_MAX:g} 之間。', 1.), 2),
        'duration': _number(meta, 'duration', DURATION_MIN, DURATION_MAX,
                            f'整段長度要在 {DURATION_MIN:g} 到 {DURATION_MAX:g} 秒之間。'),
        'fit': fit,
        'steps': _number(meta, 'steps', STEPS_MIN, STEPS_MAX, f'合成步數要在 {STEPS_MIN} 到 {STEPS_MAX} 之間。', None, int),
        'cfg': _number(meta, 'cfg', CFG_MIN, CFG_MAX, f'引導強度要在 {CFG_MIN:g} 到 {CFG_MAX:g} 之間。'),
        'tempo': None,
        'repair': meta.get('repair') is not False,
        'pauses': 'punct' if meta.get('pauses') == 'punct' else '',
        'stream': meta.get('stream') is True,
        'recording': decode_recording(meta.get('recording'), lim) if voice == 'clone' else b'',
        'embedding': decode_voice(meta.get('embedding')) if voice == 'saved' else b'',
    }
    tempo = [_number(meta, k, -TEMPO_MAX, TEMPO_MAX, f'步調和停頓要在 -{TEMPO_MAX:g} 到 {TEMPO_MAX:g} 之間。')
             for k in ('tau', 'pi')]
    if any(x is not None for x in tempo):
        p['tempo'] = tuple(x or 0. for x in tempo)
    return p


def scrub(p: dict) -> dict:
    """What may stay in memory after a job: no text, description, recording or voice."""
    return {k: p[k] for k in ('lang', 'voice', 'stream', 'chars', 'seed', 'rate') if k in p}


def public_config(lim: Limits) -> dict:
    """The part of /api/config that both demos share."""
    return {'maxChars': lim.max_chars, 'maxRaw': lim.max_raw, 'maxDesc': lim.max_desc,
            'maxRef': lim.max_ref, 'minRef': REF_MIN, 'maxCue': MAX_CUE, 'rate': [RATE_MIN, RATE_MAX],
            'duration': [DURATION_MIN, DURATION_MAX], 'steps': [STEPS_MIN, STEPS_MAX], 'cfg': [CFG_MIN, CFG_MAX],
            'tempo': TEMPO_MAX, 'places': list(PLACES), 'voices': [dict(p) for p in PRESETS]}


# ---------------------------------------------------------------------------------------------- engine calls
def pcm16(y) -> bytes:
    """float waveform -> 16-bit little-endian PCM bytes."""
    import numpy as np
    return np.round(np.clip(np.asarray(y, np.float32), -1., 1.) * 32767.).astype('<i2').tobytes()


def wav(pcm: bytes) -> bytes:
    """16-bit mono 16 kHz PCM -> WAV bytes, in memory."""
    buf = io.BytesIO()
    with wave.open(buf, 'wb') as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR); w.writeframes(pcm)
    return buf.getvalue()


def _synth(eng, *a, **k):
    y, info = eng.synth(*a, **k)
    if 'watermark' not in info:
        raise NoWatermark
    return y, info


def _stream(eng, *a, **k):
    # The engine does not report anything for a stream, so check that the watermarking wrapper is the one that runs.
    if getattr(type(eng).synth_stream, '__module__', '') != 'watermark':
        raise NoWatermark
    return eng.synth_stream(*a, **k)


def prepare(eng, warm_up: bool = True) -> dict:
    """The preset voices: {id: (description, embedding)}. With warm_up, runs every path once so no visitor waits for it."""
    voices = {}
    for p in PRESETS:
        y, info = _synth(eng, PRESET_TEXT, description=p['description'], seed=PRESET_SEED)
        voices[p['id']] = (p['description'], info['voice'])
    if warm_up:
        desc, emb = voices[PRESETS[0]['id']]
        for text in WARM_UP:                       # Mandarin, code-switch, numbers, Taiwanese, timing, stress
            _synth(eng, text, description=desc, voice=emb, seed=0)
        _synth(eng, WARM_UP[0], no_reference='prior', seed=1)
        _synth(eng, WARM_UP[0], description='聲音溫和、說故事的語氣', seed=1)
        _synth(eng, WARM_UP[0], reference=(y, SR), seed=1)
        for _ in _stream(eng, WARM_UP[0], voice=emb, seed=0, block=STREAM_BLOCK):
            pass
    eng.fe_cache.clear()
    return voices


def _voice_of(v) -> str:
    """An embedding -> base64 of 192 float32 numbers, for the page to keep or download."""
    import numpy as np
    return base64.b64encode(np.asarray(v, '<f4').reshape(192).tobytes()).decode()


def run(eng, voices: dict, p: dict):
    """One job. Yields ('audio', PCM bytes) once, or many times when p['stream'], and at the end ('done', facts).

    The options that are attributes of the engine are set for this job only. What the engine remembers of the text is
    dropped afterwards."""
    import numpy as np
    description, kw = p['description'], {'seed': p['seed'], 'rate': p['rate']}
    if p['voice'] in voices:
        description, kw['voice'] = description or voices[p['voice']][0], voices[p['voice']][1]
    elif p['voice'] == 'clone':
        kw['reference'] = (np.frombuffer(p['recording'], '<i2').astype(np.float32) / 32768., SR)
    elif p['voice'] == 'saved':
        kw['voice'] = np.frombuffer(p['embedding'], '<f4')
    elif p['voice'] == 'random':
        kw['no_reference'] = 'prior'
    if p['place']:
        description = f'{p["place"]}腔' + (f'，{description}' if description else '')
    kw['description'] = description or None
    for key in ('steps', 'cfg', 'tempo'):
        if p[key] is not None:
            kw[key] = p[key]
    if p['duration'] is not None:
        kw['duration'] = p['duration']
    kw['fit'] = p['fit']
    before = eng.pitch_retries, eng.pauses
    try:
        if not p['repair']:
            eng.pitch_retries = 0
        if p['pauses']:
            eng.pauses = p['pauses']
        nan = p['text'].startswith(NAN_TAG)
        if p['stream']:
            place, plain = eng.place_accent(kw['description']) if nan else (None, kw['description'])
            if p['voice'] in ('random', 'custom'):            # the voice synth_stream would draw itself, kept for the visitor
                kw.pop('no_reference', None)
                kw['voice'] = eng.default_voice if eng.prior is None else eng.sample_voice(plain, p['seed'])[0].float().cpu().numpy()
            n = 0
            for y in _stream(eng, p['text'], block=STREAM_BLOCK, **kw):
                n += len(y)
                yield 'audio', pcm16(y)
            info = {'place': place}
            if nan:
                info['tw_text'] = eng.tw_text(p['text'][len(NAN_TAG):])
            info['voice'] = eng.embed(kw['reference'])[0].float().cpu().numpy() if p['voice'] == 'clone' else kw['voice']
        else:
            y, info = _synth(eng, p['text'], **kw)
            n = len(y)
            yield 'audio', pcm16(y)
        facts = {'duration': round(n / SR, 2)}
        if nan and info.get('tw_text') and info['tw_text'] != p['text'][len(NAN_TAG):]:
            facts['tw_text'] = str(info['tw_text'])[:400]             # the Taiwanese text the engine actually read
        if info.get('place'):
            facts['place'] = info['place']
        if info.get('voice') is not None:
            facts['voice_data'] = _voice_of(info['voice'])
        late = max([c.get('late_seconds', 0.) for c in info.get('chunks', [])] + [info.get('overflow_seconds', 0.)])
        if late > .05:
            facts['late'] = round(late, 2)                            # speech that did not fit into its time window
        yield 'done', facts
    finally:
        eng.pitch_retries, eng.pauses = before
        eng.fe_cache.clear()


def classify(e: Exception) -> tuple[str, str]:
    """An engine exception -> (key of MESSAGES, detail for the visitor). Details only for problems in their own text."""
    name, msg = type(e).__name__, str(e)
    if name == 'NoWatermark':
        return 'watermark', ''
    if name in ('MarkupError', 'Unsupported'):
        return 'markup', msg[:200]
    if name == 'OutOfMemoryError' or 'out of memory' in msg.lower():
        return 'oom', ''
    return 'error', ''
