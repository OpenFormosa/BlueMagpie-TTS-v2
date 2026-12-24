"""How the page's request becomes a call of the engine (synthesis.py), checked against an engine that only takes notes."""
import base64
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import synthesis as S  # noqa: E402
from fake_engine import FakeEngine  # noqa: E402

LIM = S.Limits()
VOICE = base64.b64encode(np.arange(1, 193, dtype='<f4').tobytes()).decode()


class Notes(FakeEngine):
    def __init__(self):
        super().__init__(delay=0.); self.calls = []

    def note(self, kind, text, kw):
        self.calls.append((kind, text, kw, self.pitch_retries, self.pauses)); self.fe_cache[text] = 1

    def synth(self, text, **kw):
        self.note('synth', text, kw)
        return super().synth(text, **kw)

    def synth_stream(self, text, **kw):
        self.note('stream', text, kw)
        yield from super().synth_stream(text, **kw)

    synth_stream.__module__ = 'watermark'


def call(**meta):
    eng = Notes(); voices = S.prepare(eng, warm_up=False); eng.calls.clear()
    out = list(S.run(eng, voices, S.parse_request({'text': '你好嗎。', **meta}, LIM)))
    assert (eng.pitch_retries, eng.pauses, eng.fe_cache) == (3, 'model', {})          # the job leaves nothing behind
    assert out[-1][0] == 'done' and all(k == 'audio' for k, _ in out[:-1])
    (kind, text, kw, retries, pauses), = eng.calls
    return kind, text, kw, retries, pauses, out, voices


def test_defaults_are_the_engine_defaults():
    kind, text, kw, retries, pauses, out, voices = call()
    assert (kind, text, retries, pauses) == ('synth', '你好嗎。', 3, 'model')
    assert kw == {'seed': 0, 'rate': 1.0, 'fit': 'auto', 'description': S.PRESETS[0]['description'], 'voice': voices['bright'][1]}
    assert len(out) == 2 and out[-1][1]['duration'] == pytest.approx(len(out[0][1]) / 32000, abs=.01)


def test_voices():
    assert call(voice='random', seed=4)[2] == {'seed': 4, 'rate': 1.0, 'fit': 'auto', 'description': None, 'no_reference': 'prior'}
    assert call(voice='custom', description='聲音溫和')[2] == {'seed': 0, 'rate': 1.0, 'fit': 'auto', 'description': '聲音溫和'}
    x = (np.sin(np.arange(48000) / 20) * 8000).astype('<i2')
    kw = call(voice='clone', consent=True, recording=base64.b64encode(x.tobytes()).decode(), description='很開心')[2]
    assert kw['description'] == '很開心' and kw['reference'][1] == 16000 and np.allclose(kw['reference'][0] * 32768, x)
    kw = call(voice='saved', consent=True, embedding=VOICE)[2]
    assert np.allclose(kw['voice'], np.arange(1, 193) / np.linalg.norm(np.arange(1, 193)))
    assert call(voice='calm', description='很開心')[2]['description'] == '很開心'                  # same voice, other style


def test_options():
    kind, text, kw, retries, pauses, *_ = call(duration=4, fit='max', steps=6, cfg=2, tau=1, repair=False, pauses='punct', rate=1.2)
    assert (kw['duration'], kw['fit'], kw['steps'], kw['cfg'], kw['tempo'], kw['rate']) == (4, 'max', 6, 2, (1, 0), 1.2)
    assert (retries, pauses) == (0, 'punct')
    kind, text, kw, *_ , out, _ = call(lang='nan', place='臺北', description='語氣溫和')
    assert text == '[台語]你好嗎。' and kw['description'] == '臺北腔，語氣溫和' and out[-1][1]['place'] == '臺北'
    assert call(text='[台語]你好。')[1] == '[台語]你好。' and call(place='臺北')[2]['description'] == S.PRESETS[0]['description']


def test_stream():
    kind, text, kw, *_, out, _ = call(stream=True, voice='custom', description='聲音溫和')
    assert kind == 'stream' and kw['block'] == S.STREAM_BLOCK and kw['voice'] is FakeEngine.default_voice and len(out) > 2
    assert out[-1][1]['voice_data'] and 'no_reference' not in kw


def test_unmarked_stream_is_refused():
    class Bare(FakeEngine):
        def synth_stream(self, *a, **k):
            yield np.zeros(10)
    eng = Bare(delay=0.); p = S.parse_request({'text': '你好。', 'stream': True}, LIM)
    with pytest.raises(S.NoWatermark) as e:
        list(S.run(eng, {'bright': ('', eng.default_voice)}, p))
    assert S.classify(e.value)[0] == 'watermark'


def test_text_limits_count_what_is_spoken():
    assert S.spoken_length('[台語][好食]{台:hó-tsia̍h}，{0.5s}好。') == 5
    assert S.clean_text('一\n二。\n三', LIM) == '一，二。三'
    S.clean_text('[' + '好' * 200 + ']{重}', LIM)
    for bad in ('好' * 201, '好{0.1s}' * 90, '{1s}', '[]{重}', '{10s}' * 7 + '好'):
        with pytest.raises(S.Reject):
            S.clean_text(bad, LIM)


def test_scrub_keeps_no_visitor_data():
    p = S.parse_request({'text': '你好。', 'voice': 'saved', 'consent': True, 'embedding': VOICE, 'description': '很開心'}, LIM)
    assert set(S.scrub(p)) == {'lang', 'voice', 'stream', 'chars', 'seed', 'rate'}
