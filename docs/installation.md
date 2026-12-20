# Installation

The system needs three things: this code, the **weight bundle** (`OpenFormosa/BlueMagpie-TTS-v2`, 2.6 GB) and the frozen
**text encoder** (`OpenFormosa/barbet-1b-structured-sft`, 2.3 GB, Apache-2.0), plus one Python environment.

## 1. Python environment

Python 3.10–3.12 (the release was tested on 3.12). Install PyTorch for your machine first (https://pytorch.org), then

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

`requirements.txt` notes the versions of the release test (torch 2.11, transformers 5.24, onnxruntime 1.32).
Use torch below 2.16: torch 2.16 removed `torch.jit.script`, and the watermark package (audioseal 0.2.1) then fails to
import (seen on macOS with Python 3.12, 2026-12-20).
Inference runs on a GPU (about 5.3 GB of GPU memory) or on the CPU (about 6 GB of RAM); speed table in
[inference.md](inference.md). The optional `mamba-ssm` and `causal-conv1d` kernels only speed up the text encoder on a
GPU; the published numbers were measured without them.

The Mandarin front end (dictionary, G2P for unknown words, word segmentation) runs in this same environment. It uses the
two pieces of the Montreal Forced Aligner that inference needs, copied into `renderer-v5/mfa_lite/` (MIT), on top of
Pynini, spacy-pkuseg, dragonmapper and hanziconv. The engine starts it as a subprocess with `python3` from `PATH`
(override with `AF_FRONTEND_PYTHON`), so activate the environment first.

pip has Pynini wheels for Linux x86_64 only. On macOS install it with conda first:
`conda install -c conda-forge pynini=2.1.7`.

On Apple silicon, the optional MLX backend runs the flow and the text encoder about 2 to 2.5 times faster than PyTorch MPS:
`pip install mlx "barbet[mlx] @ git+https://github.com/OpenFormosa/Barbet"`, then `Engine(device='mps', mlx=True)` or
`scripts/synth.py --device mps --mlx` ([inference.md](inference.md#apple-silicon-mlx)).

On first use the word segmenter downloads its models (`spacy_ontonotes`, `postag`, a few MB) into `~/.pkuseg`; set
`PKUSEG_HOME` to a directory with a copy when the machine is offline.

Fine-tuning also needs forced alignment, which uses the full Montreal Forced Aligner with Kaldi. That is a separate conda
environment, `environment-frontend.yml`; see [finetune.md](finetune.md). Inference does not need it.

## 2. Weights and text encoder

Request access on https://huggingface.co/OpenFormosa/BlueMagpie-TTS-v2 (approved automatically), log in with
`hf auth login`, then

```bash
python scripts/download_assets.py           # -> assets/BlueMagpie-TTS-v2, assets/barbet-1b-structured-sft, and links the tables
```

The text encoder is pinned to commit `25f6d3f1b6e0ce24e14c6f57ea12fc5d461df521`, the one the renderer was trained with.
If you keep the files elsewhere, point the code at them and link the tables once:

```bash
export AF_BUNDLE=/data/BlueMagpie-TTS-v2 AF_TEXT_LM=/data/barbet-1b-structured-sft
python scripts/install_assets.py --bundle "$AF_BUNDLE"
```

`install_assets.py` links 17 small tables of the bundle (lexicons, reading tables, duration statistics) and, when the
bundle has them, the two forced aligners for fine-tuning to the places next to the modules that read them; it is safe to
run again. It also builds the table of Taiwanese place accents from `tables/kautian.ods`
([taiwanese.md](taiwanese.md#accent-by-place-地區腔調)). Check the download with `cd assets/BlueMagpie-TTS-v2 && sha256sum -c SHA256SUMS`.

## Environment variables

| Variable | Default | Meaning |
|---|---|---|
| `AF_BUNDLE` | `assets/BlueMagpie-TTS-v2` | the weight bundle |
| `AF_TEXT_LM` | `assets/barbet-1b-structured-sft` | the frozen text encoder |
| `AF_FRONTEND_PYTHON` | `python3` on `PATH` | Python that runs the text front end (and, for fine-tuning, the alignment scripts) |
| `PKUSEG_HOME` | `~/.pkuseg` | word-segmenter models |
| `ZH2TW_URL` | unset | OpenAI-compatible server for Mandarin → written Taiwanese ([taiwanese.md](taiwanese.md)) |
| `AF_ZH2TW_EXAMPLES` | unset | JSON-lines file of `{"zh", "tw"}` sentence pairs used as in-context examples by that client |
| `AF_AUDIO_ROOT` | `.` | root of relative audio paths in training tables ([finetune.md](finetune.md)) |

For offline machines also set `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1` after the download.

## What is in the bundle

| File | Content |
|---|---|
| `renderer.safetensors`, `renderer_config.json` | the acoustic renderer (flow matching, 8 steps) |
| `timing_speech.pt` | duration model: the timeline of every phone and pause |
| `base/model_config.json`, `base/frozen_parts.pt`, `base/codec/` | configuration of the base system; frozen conditioner / normaliser / duration-cost modules |
| `codec32_semantic_vae.pt`, `codec128_normalization.pt` | 32-d semantic VAE (speech latent; encoder + 16 kHz decoder) and its normalisation |
| `voice_prior.pt` | samples a speaker embedding when there is no reference |
| `tempo_estimator.pt` | reference audio → tempo of the speaker |
| `g2p_en.pt`, `number_reading_head.pt` | English G2P; LM-based number-reading head |
| `tg_pred.pt` | Taiwanese tone-group predictor |
| `tables/` | reading tables and lexicons, duration statistics, recording-condition presets, pronunciation memo; `kautian.ods`, the Ministry of Education's Taiwanese dictionary file, unchanged (CC BY-ND 3.0 TW), for place accents |
| `aligners/` | forced aligners for fine-tuning (code-switching, Taiwanese) |
| `third_party/` | CAM++ (the ONNX file distributed with CosyVoice), CMUdict, the Mandarin MFA dictionary and G2P model (with their licenses) |
| `watermark/` | the watermark component (MIT) |
| `SHA256SUMS` | checksums |

## Check the installation

```bash
python release/smoke.py out/smoke --device cuda:0      # 12 functions; every line must end without FAILED
```

## Troubleshooting

* **`FileNotFoundError ... assets/BlueMagpie-TTS-v2`**: set `AF_BUNDLE` / `AF_TEXT_LM`, or run `scripts/download_assets.py`.
* **The front end fails to start** (`pynini` or `dragonmapper` not found): the engine runs the front end with `python3`
  from `PATH`. Activate the environment of step 1, or set `AF_FRONTEND_PYTHON` to its Python.
* **`[台語]` with Mandarin text is read word by word**: expected without `ZH2TW_URL` ([taiwanese.md](taiwanese.md)).
* **Slow first sentence**: the engine loads the text encoder, the renderer and the front end on construction.
