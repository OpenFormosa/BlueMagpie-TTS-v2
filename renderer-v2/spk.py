#!/usr/bin/env python3
"""CAM++ speaker embedding (192-d, 3D-Speaker zh-cn 200k speakers; the ONNX file shipped with CosyVoice2, CPU onnxruntime).
Feature recipe = CosyVoice frontend: 16 kHz mono float [-1,1] -> kaldi fbank 80 bins, dither 0 -> per-utterance mean norm."""
import os
from pathlib import Path

import numpy as np
import torch
import torchaudio.compliance.kaldi as kaldi

ONNX = Path(os.environ.get('AF_BUNDLE', Path(__file__).resolve().parents[1] / 'assets/BlueMagpie-TTS-v2')) / 'third_party/campplus.onnx'
DIM = 192


class CamPlus:
    def __init__(self, threads=1):
        import onnxruntime as ort
        o = ort.SessionOptions()
        o.intra_op_num_threads = threads; o.inter_op_num_threads = 1
        o.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(str(ONNX), sess_options=o, providers=['CPUExecutionProvider'])
        self.input = self.session.get_inputs()[0].name

    def __call__(self, wav16k):
        """wav16k: 1-D float32 numpy at 16 kHz (>= 0.2 s) -> L2-normalised 192-d float32"""
        x = torch.from_numpy(np.ascontiguousarray(wav16k, dtype=np.float32))[None]
        f = kaldi.fbank(x, num_mel_bins=80, dither=0, sample_frequency=16000)
        f = f - f.mean(0, keepdim=True)
        e = self.session.run(None, {self.input: f[None].numpy()})[0].reshape(-1).astype(np.float32)
        return e / max(float(np.linalg.norm(e)), 1e-8)
