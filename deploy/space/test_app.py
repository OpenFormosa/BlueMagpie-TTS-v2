"""The Space with the model replaced by tones (needs gradio, spaces and torch, no weights):  pytest deploy/space"""
import base64
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip('gradio'); pytest.importorskip('spaces')
os.environ['TTS_FAKE'] = '1'
sys.path.insert(0, str(Path(__file__).resolve().parent))
import app  # noqa: E402

app.ENG.delay = 0.


def ask(**meta):
    """(PCM bytes, number of pieces, last message) of one request."""
    got = [json.loads(m) for m in app.synthesize(json.dumps({'text': '出門的時候記得順便把垃圾拿去丟。', **meta}))]
    audio = [base64.b64decode(m['audio']) for m in got if 'audio' in m]
    return b''.join(audio), len(audio), got[-1]


def test_one_request():
    pcm, pieces, last = ask()
    assert pieces == 1 and last['status'] == 'done' and last['duration'] == pytest.approx(len(pcm) / 32000, abs=.01)
    assert last['seconds'] >= 0 and 'first_audio' not in last and app.VOICES.keys() == {'bright', 'lively', 'calm'}


def test_clone_and_stream():
    x = base64.b64encode((np.sin(np.arange(64000) / 20) * 8000).astype('<i2').tobytes()).decode()
    pcm, pieces, last = ask(voice='clone', recording=x, consent=True, stream=True)
    assert pieces > 2 and last['status'] == 'done' and last['voice_data'] and last['first_audio'] <= last['seconds']
    assert ask(voice='saved', embedding=last['voice_data'], consent=True)[2]['status'] == 'done'
    assert '同意' in ask(voice='clone', recording=x)[2]['message']


def test_refusals_and_errors():
    assert '最多 200' in ask(text='好' * 201)[2]['message']
    assert '標記' in ask(text='__markup__')[2]['message']
    assert ask(text='__fail__')[2] == {'status': 'error', 'message': app.MESSAGES['error']}
    for raw in ('', 'x', '[]'):
        assert json.loads(list(app.synthesize(raw))[-1])['status'] == 'error'
    quota = type('ZeroGPUQuotaExceeded', (Exception,), {})('no more')
    assert '免費 GPU 時間用完' in app.explain(quota)[0]
    assert '沒有登入' in app.explain(type(quota)('You have exceeded your ZeroGPU runs limit. Authenticate ...'))[0]


def test_the_log_never_shows_the_text(capfd, monkeypatch):
    def broken(eng, voices, p):
        raise KeyError(p['text'])
        yield
    secret = '這句話不能進紀錄。'
    ask(text=secret + '__markup__')
    monkeypatch.setattr(app, 'run', broken)
    with pytest.raises(RuntimeError, match='KeyError at') as e:
        list(app.on_gpu(app.read(json.dumps({'text': secret})), app.VOICES))
    assert e.value.__suppress_context__ and secret not in str(e.value)
    assert ask(text=secret)[2] == {'status': 'error', 'message': app.MESSAGES['error']}
    assert secret not in ''.join(capfd.readouterr())


def test_reserved_gpu_time():
    p = {'chars': 15, 'duration': None}
    assert app.gpu_seconds(p, {'bright': 1}) <= 12 < app.gpu_seconds(p, None)
    assert app.gpu_seconds({'chars': 200, 'duration': 30}, {'bright': 1}) >= 40


def test_weights_come_from_the_mounted_repository(tmp_path, monkeypatch):
    got, folder = [], tmp_path / 'weights'
    def download(repo, local_dir, **_):
        got.append(repo); Path(local_dir).mkdir(parents=True, exist_ok=True)
        return str(local_dir)
    monkeypatch.setattr('huggingface_hub.snapshot_download', download)
    monkeypatch.setattr(app.subprocess, 'run', lambda *a, **k: None)
    monkeypatch.setitem(sys.modules, 'spacy_pkuseg', type('stub', (), {'pkuseg': staticmethod(lambda postag: None)}))
    monkeypatch.setattr(app, 'MOUNT', folder); monkeypatch.setattr(app, 'CODE', tmp_path)
    monkeypatch.setenv('AF_BUNDLE', ''); monkeypatch.delenv('AF_BUNDLE')
    app.fetch_weights()                                  # nothing mounted: both are downloaded
    assert got == ['OpenFormosa/BlueMagpie-TTS-v2', app.TEXT_LM]
    folder.mkdir(); (folder / 'renderer.safetensors').touch(); got.clear(); monkeypatch.delenv('AF_BUNDLE')
    app.fetch_weights()
    assert os.environ['AF_BUNDLE'] == str(folder) and got == [app.TEXT_LM]


def test_loading_does_not_start_the_cuda_driver(monkeypatch):
    """transformers asks this at every forward. The real answer starts the driver, and then no request gets a GPU."""
    asked = []
    monkeypatch.setattr(app, 'ZERO', True)
    monkeypatch.setattr(app.torch.cuda, 'is_current_stream_capturing', lambda: asked.append(1) or False)
    from transformers.utils.import_utils import is_cuda_stream_capturing
    with app.no_gpu_yet():
        assert is_cuda_stream_capturing() is False and not asked
    is_cuda_stream_capturing()
    assert asked


def test_page():
    assert 'space.js' in app.PAGE and 'zaoseq.com' not in app.PAGE.split('<footer>')[1].split('<script>')[0]


def test_built_folder_has_all_the_code(tmp_path):
    build = subprocess.run(['bash', str(Path(__file__).with_name('build.sh')), str(tmp_path)], capture_output=True, text=True)
    if 'uncommitted changes' in build.stdout:
        pytest.skip('build.sh takes the code from the commit; commit first')
    assert build.returncode == 0, build.stdout + build.stderr
    code = 'import sys; sys.path.insert(0, sys.argv[1]); import engine; print(engine.__file__)'
    run = subprocess.run([sys.executable, '-c', code, str(tmp_path / 'engine' / 'renderer-v5')], capture_output=True, text=True, cwd=tmp_path)
    assert run.returncode == 0 and str(tmp_path) in run.stdout, run.stderr


def test_zz_stops_for_good_without_the_watermark():
    assert ask(text='__nowm__')[2]['message'] == app.MESSAGES['watermark']
    assert ask()[2]['message'] == app.MESSAGES['watermark']
