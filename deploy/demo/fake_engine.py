"""Stands in for the model (TTS_FAKE=1): tones whose length follows the text, so the queue, the limits, the API and the
web page can be tested on any machine without weights. Words such as __fail__ in the text make it fail on purpose."""
from __future__ import annotations

import time

import numpy as np

from synthesis import NAN_TAG, SR, NoWatermark


class MarkupError(ValueError):
    """The stub's stand-in for control.MarkupError."""


class FakeEngine:
    prior, default_voice = None, np.full(192, 192 ** -.5, np.float32)

    def __init__(self, delay: float = .3):
        self.delay, self.pitch_retries, self.pauses, self.fe_cache = delay, 3, 'model', {}

    def place_accent(self, description):
        place, _, rest = (description or '').partition('腔')
        return (place, rest.lstrip('，')) if len(place) == 2 else (None, description)

    def tw_text(self, text):
        return text + '（測試）'

    def embed(self, reference):
        """Something that depends on the recording: its loudness in 192 slices."""
        import torch
        v = np.array([np.abs(x).mean() + 1e-3 for x in np.array_split(np.asarray(reference[0], np.float32), 192)], np.float32)
        return torch.from_numpy(v / np.linalg.norm(v))[None]

    def _tone(self, text, seed, rate, duration, voice, reference):
        if '__fail__' in text:
            raise RuntimeError('stub failure')
        if '__markup__' in text:
            raise MarkupError('stub cannot read this')
        n = int(SR * (duration or min(20., .5 + .1 * len(text)) / rate))
        pitch = 220 + 30 * (seed % 8)
        if voice is not None:
            pitch += 200 * float(np.asarray(voice)[0])
        if reference is not None:
            pitch += 100
        t = np.arange(n, dtype=np.float32) / SR
        return (.1 * np.sin(2 * np.pi * pitch * t)).astype(np.float32)

    def synth(self, text, description=None, reference=None, seed=0, steps=None, cfg=2.5, rate=1., no_reference='anchor',
              voice=None, duration=None, fit='auto', tempo=None):
        time.sleep(self.delay)
        y = self._tone(text, seed, rate, duration, voice, reference)
        own = np.asarray(voice, np.float32) if voice is not None else None if reference is None else self.embed(reference)[0].numpy()
        info = {'seconds': len(y) / SR, 'voice': self.default_voice if own is None else own, 'watermark': {}, 'chunks': []}
        if text.startswith(NAN_TAG):
            info.update(tw_text=self.tw_text(text[len(NAN_TAG):]), place=self.place_accent(description)[0])
        if '__nowm__' in text:
            info.pop('watermark')
        return y, info

    def synth_stream(self, text, description=None, reference=None, seed=0, steps=None, cfg=2.5, rate=1., voice=None,
                     duration=None, fit='auto', tempo=None, block=10):
        if '__nowm__' in text:
            raise NoWatermark
        y = self._tone(text, seed, rate, duration, voice, reference)
        for a in range(0, len(y), block * 320):
            time.sleep(self.delay / 10)
            yield y[a:a + block * 320]
            if '__break__' in text:
                raise RuntimeError('stub failure halfway')

    synth_stream.__module__ = 'watermark'            # the real wrapper lives in renderer-v5/watermark.py; synthesis.py checks it
