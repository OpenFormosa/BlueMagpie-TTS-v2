"""Shared paths/helpers for the v2 renderer (speaker description in the Barbet prompt + speaker embedding).

Code is found relative to this file (REPO = the repository root, which holds src/).  G = the weight bundle (AF_BUNDLE, default
assets/BlueMagpie-TTS-v2), RELEASE = the frozen text encoder (AF_TEXT_LM, default assets/barbet-1b-structured-sft); scripts/download_assets.py
fetches both."""
import json, os, sqlite3
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
G = Path(os.environ.get('AF_BUNDLE', REPO / 'assets/BlueMagpie-TTS-v2'))
V2 = G / 'renderer-v2'
DATA = V2 / 'data'
ELIG = G / 'renderer-rebuild/work-full-v1/renderer-eligibility'
TRAIN = ELIG / 'train.jsonl'
AUDIO_ROOT = Path(os.environ.get('AF_AUDIO_ROOT', '.'))      # root of relative audio paths in training tables
RELEASE = os.environ.get('AF_TEXT_LM', str(G / 'text_encoder' if (G / 'small.json').exists() else REPO / 'assets/barbet-1b-structured-sft'))      # a small bundle (renderer-v5/small.py) brings its own
BINDINGS = G / 'renderer-rebuild/work-full-v1/native-unit-bindings'
OLD_RUN = G / 'base'                      # the base system: model_config.json + frozen_parts.pt
N_TRAIN = 9639839
MAX_DESC_CHARS = 160


def ro(path):
    return sqlite3.connect(f'file:{path}?mode=ro&immutable=1', uri=True, check_same_thread=False)


def describe(labels):
    """The system-message text of the prompt.  None when the window has no single-speaker voice description
    (multi-speaker windows have voice_description = null).  This exact format is the model's prompt interface."""
    voice = (labels.get('voice_description') or '').strip()
    if not voice:
        return None
    text = '說話者聲音：' + voice
    for key, name in (('delivery', '說話方式：'), ('emotion', '情緒：')):
        value = (labels.get(key) or '').strip()
        if value:
            text += name + value
    return text[:MAX_DESC_CHARS].replace('\n', ' ')


class Manifest:
    """Row-indexed random access to the 258 GB training manifest (no re-hashing; the index was built by the rebuild)."""
    def __init__(self, path=TRAIN):
        self.db = ro(str(path) + '.index.sqlite3')
        self.fd = os.open(path, os.O_RDONLY)

    def raw(self, i):
        rid, off, n = self.db.execute('SELECT record_id,offset,length FROM offsets WHERE id=?', (int(i),)).fetchone()
        return rid, os.pread(self.fd, n, off)

    def __getitem__(self, i):
        return json.loads(self.raw(i)[1])

    def span(self, a, b):
        return self.db.execute('SELECT id,record_id,offset,length FROM offsets WHERE id>=? AND id<? ORDER BY id', (a, b)).fetchall()
