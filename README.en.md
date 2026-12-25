<p align="center"><img src="docs/images/banner.png" alt="BlueMagpie-TTS V2" width="100%"></p>

# BlueMagpie-TTS V2

BlueMagpie-TTS V2 is a text-to-speech model that speaks Taiwan Mandarin and Taigi, for developers and researchers who need local pronunciation. Pronunciation, duration, pauses, and emphasis are written directly in the input text, with no retraining.

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache%202.0-0b6b50?style=flat-square" alt="License: Apache 2.0"></a>
  <a href="https://huggingface.co/OpenFormosa/BlueMagpie-TTS-v2"><img src="https://img.shields.io/badge/Hugging%20Face-model-154f83?style=flat-square" alt="Hugging Face"></a>
  <a href="https://tts.openformosa.com/"><img src="https://img.shields.io/badge/demo-try%20it-c64332?style=flat-square" alt="Demo"></a>
  <img src="https://img.shields.io/badge/python-3.10%E2%80%933.12-64584c?style=flat-square" alt="Python 3.10 to 3.12">
  <a href="https://discord.gg/N4YnrjjcW7"><img src="https://img.shields.io/badge/Discord-join-17120d?style=flat-square" alt="Discord"></a>
</p>

<p align="center"><a href="README.md">繁體中文</a> · <b>English</b></p>

<p align="center">
  <a href="https://tts.openformosa.com/">Try it</a> · <a href="https://huggingface.co/spaces/voidful/BlueMagpie-TTS-v2-Demo">HF demo</a> · <a href="https://huggingface.co/OpenFormosa/BlueMagpie-TTS-v2">Model</a> · <a href="docs/">Docs</a> · <a href="https://openformosa.com/community/">Community</a>
</p>

## Why

Some TTS systems do not read Chinese the way it is commonly read in Taiwan. For example, 垃圾 (garbage) is commonly read lè sè in Taiwan, but some systems can only read it lā jī. Taigi is harder still: most existing systems cannot speak it at all.

BlueMagpie-TTS V2 lets the text side decide pronunciation and accent. The acoustic model only handles voice timbre, so changing the voice does not change the pronunciation. A duration model first lays out a timeline, and the whole utterance is then generated at once. Duration, pauses, and emphasis are therefore inputs at inference time.

The Taiwan blue magpie is one of the animals that represent Taiwan, known for its loud call. We want this model to speak the way Taiwan speaks.

## Quick start

### Local container (Docker, Podman, or OrbStack)

The CPU image includes Python 3.12 and the inference dependencies, so you do not need a Python environment on the host. Start your container engine, then choose one line to run from the repository root:

| Engine | Shell command |
| --- | --- |
| Docker | `ctr() { docker "$@"; }` |
| Podman | `ctr() { podman "$@"; }` |
| OrbStack (macOS) | `ctr() { docker --context orbstack "$@"; }` |

Follow the [container guide](docs/container.md#prepare-the-model-files) to download the weights, or place your existing `BlueMagpie-TTS-v2/` and `barbet-1b-structured-sft/` directories under `$DATA_DIR/assets/` as defined below. Build the image and synthesize offline (skip the build if you already built it while following the guide):

```sh
ctr build -t bluemagpie-tts-v2:local .
DATA_DIR="${BLUEMAGPIE_DATA_DIR:-$HOME/.local/share/openformosa/bluemagpie-tts-v2}"
mkdir -p "$DATA_DIR/out"
ctr run --rm --network none \
  -v "$DATA_DIR/assets:/assets:ro" -v "$DATA_DIR/out:/out" \
  bluemagpie-tts-v2:local '出門的時候記得順便把垃圾拿去丟。' -o /out/hello.wav
```

The WAV is saved to `$DATA_DIR/out/hello.wav` on the host. On macOS, start the Podman machine first if using Podman; see the [container guide](docs/container.md) for setup.

### Native Python environment

1. Create a Python environment and install the packages. Request access on the [model page](https://huggingface.co/OpenFormosa/BlueMagpie-TTS-v2) (approved automatically), then log in to Hugging Face:

   ```bash
   git clone https://github.com/OpenFormosa/BlueMagpie-TTS-v2 && cd BlueMagpie-TTS-v2
   python3 -m venv .venv && source .venv/bin/activate
   pip install -r requirements.txt
   hf auth login
   ```

2. Download the weights and synthesize your first sentence:

   ```bash
   python scripts/download_assets.py
   python scripts/synth.py "出門的時候記得順便把垃圾拿去丟。" -o hello.wav --device cpu
   ```

3. Open `hello.wav`. You should hear 垃圾 read as lè sè.

## Installation

| Item | Requirement |
| --- | --- |
| Python | 3.10 to 3.12 |
| OS | Linux (tested); on macOS, install pynini with conda first |
| Hardware | CPU is enough; an NVIDIA GPU is faster (about 6 GB of GPU memory) |
| Disk | About 5 GB (weights 2.6 GB, Barbet text encoder 2.3 GB), plus the Python environment |

The text front end (word segmentation and pronunciation) runs in the same Python environment. It uses a bundled subset of the Montreal Forced Aligner (`renderer-v5/mfa_lite/`), so inference needs no conda. Only forced alignment for fine-tuning needs the full MFA environment (`environment-frontend.yml`); see the [fine-tuning tutorial](docs/tutorials/05-finetune.md). See the [installation tutorial](docs/tutorials/01-install.md) for full steps.

## Usage

### Taiwan Mandarin, English, and code-switching

English words in a sentence are read as English. Numbers are read according to their context.

```python
import sys; sys.path.insert(0, "renderer-v5")
from engine import Engine
eng = Engine(device="cpu")

y, info = eng.synth("這個 model 的 learning rate 要調小一點，不然 loss 會爆掉。")
y, info = eng.synth("臺北 101 一共有 101 層樓。")
```

### Taigi

Start the sentence with `[台語]`. Inside a Mandarin sentence, you can also mark a single Taigi word with Tâi-lô.

```python
y, info = eng.synth("[台語]阮阿母逐日去菜市仔買雞肉。")
y, info = eng.synth("這家店的滷肉飯真的[好食]{台:hó-tsia̍h}，下次再來。")
```

Name a place's accent in the voice description, for example 臺北腔 or 用宜蘭口音, to use that place's readings:

```python
y, info = eng.synth("[台語]阮阿母逐日去菜市仔買雞肉。", description="臺北腔，語氣溫和")
```

The readings come from the 語音差異 sheet of the Ministry of Education's 臺灣台語常用詞辭典 (10 places, about 400 characters). Other characters follow two general rules for 偏泉 and 偏漳 accents. Only readings change; intonation is still the model's. The model does not always say the reading it is given, and this release has not been measured on accents. Places and limits: [Taigi notes](docs/taiwanese.md#accent-by-place-地區腔調).

### Precise control of pronunciation, duration, pauses, and emphasis

Square brackets mark a span of text. Curly braces give its attributes.

```python
y, info = eng.synth("他[還]{hai2}沒[還]{huan2}錢。")
y, info = eng.synth("我想一想，{1.0s}好吧，[就這樣決定了]{2.5s}。")
y, info = eng.synth("我沒有說他偷了我的[錢]{重}。")
```

### Choosing a voice

Describe a voice in one sentence, or let the model create a new one. Cloning a real person's voice requires that person's explicit consent. See the [voice tutorial](docs/tutorials/04-voices.md).

```python
y, info = eng.synth("歡迎收聽今天的節目。", description="音高偏高、咬字清楚、播報式語調")
y, info = eng.synth("大家好。", no_reference="prior", seed=3)
```

## Results

All numbers come from automatic scoring. There is no human listening test. No test sentence was used in training.

| Item | Condition | Result |
| --- | --- | ---: |
| Taiwan Mandarin character error rate ↓ | 300 sentences we wrote; speech recognized back to text and compared | **1.1%** |
| Code-switching error rate ↓ | 100 sentences we wrote; Chinese counted by character, English by word; English word accuracy 89.6% | **2.6%** |
| Character error rate at another speed ↓ | Same 300 sentences at `rate=0.75` / `rate=1.6`, which come out at about 0.76× / 1.5× speed | **1.1% / 1.6%** |
| Number reading accuracy ↑ | 16,363 numbers; rules alone give 88.8% | **97.1%** |
| Voice similarity ↑ | One 3 to 6 s reference clip from each of 50 speakers; CAM++ speaker embedding cosine similarity | **0.61** |
| Requested duration error ↓ | The timeline uses a 10 ms grid | **0 ms** |

**Update, 2026-12-24:** New weights. The engine also finds places where the pitch suddenly jumps, which sound like a voice crack, and renders only that part again. The automatic naturalness score UTMOS (1 to 5) rises from 3.43 to 3.69 on Mandarin and from 3.34 to 3.74 on code-switching. If you downloaded before this date, fetch `renderer.safetensors` from Hugging Face again and update this code. Full comparison in [eval/README.md](eval/README.md).

**Update, 2026-12-25:** Only the code changed, so the weights need no new download. There are two changes. The first is about tones. The front end used to give some characters a tone that they do not have in Taiwan, for example 會 with a third tone. Now a character only gets tones that it has in Taiwan, and 一, 不 and two third tones in a row are written as they are spoken. The share of these syllables that is heard with the right tone rose from 49% to 69% (judged by a program that is itself right about 82% of the time). Speech is about 3% longer. The second is about voice cracks. The engine looks at a finer pitch track, and the pitch jumps in English fell from 2.4 to 1.7 per minute, the same as in recordings of people. All rows above except numbers and duration were measured again with the new code.

**How to read this:** Out of every 100 Mandarin characters, the recognizer mishears about 1. This includes the recognizer's own mistakes. Fast speech has slightly more errors, so listen before you use it. Voice similarity is a machine judgment, not how alike two voices sound to people. The score uses the same CAM++ model that the engine uses to clone a voice, so it may be optimistic. This release has no automatic Taigi score; see the [Taigi notes](docs/taiwanese.md).

**Speed:**

| Hardware | Short sentence (about 3 s of speech) | Paragraph (about 27 s of speech) |
| --- | ---: | ---: |
| One NVIDIA GPU | 2.5 s | 3.0 s |
| CPU, 12 threads | 8.5 s | 24.7 s |

Short sentences carry a fixed cost from the default self-anchoring: the first chunk is rendered once to fix the voice. Pass `voice=` when you reuse a voice to skip this step. Loading the engine takes another 10 s to 1 min. This table was measured before the repair of voice cracks, which takes about 60% more time on average and three to four times as long for a few difficult sentences; `Engine(pitch_retries=0)` turns it off.

The test sentences and the scoring method are in [eval/](eval/). Training data is not released.

## Documentation

Tutorials are currently in Traditional Chinese.

- [Installation](docs/tutorials/01-install.md) · [Container guide (Docker, Podman, OrbStack)](docs/container.md)
- [First sentence](docs/tutorials/02-first-sentence.md)
- [Precise control](docs/tutorials/03-control.md)
- [Voices and consent](docs/tutorials/04-voices.md)
- [Fine-tuning](docs/tutorials/05-finetune.md)
- [Markup reference](docs/markup.md), [inference parameters](docs/inference.md), [Taigi](docs/taiwanese.md), [small bundle](docs/small.md)
- [Usage report](docs/USAGE_REPORT.md): for general readers

## Limitations

- Outputs carry a watermark. To check whether a clip was synthesized by BlueMagpie, send it to hello@openformosa.com. Later processing can break the watermark. A match does not prove origin, and a missing watermark does not prove a recording is real. Please still label synthesized speech "AI-generated speech".
- No human listening test; all numbers come from automatic scoring.
- Output is 16 kHz only. It suits speech, not music production.
- This release has no automatic Taigi score; the example sentences were only checked for meaning with a speech recognizer. Prosody in long Taigi sentences is flat, and unseen voices make more errors in Taigi.
- Turning Mandarin text into Taigi needs a separate rewriting service. Without it, words are read one by one as written.
- Place accents change readings only. Places beyond the dictionary's ten are our approximation, and this release has not measured how often the model follows the readings.
- Only synthesize your own voice, or a voice whose owner has given explicit consent. See the [Acceptable Use Policy](https://openformosa.com/acceptable-use/).

## Contributing

OpenFormosa is a community project. Everyone can be a contributor.

- Questions and discussion: [Discord](https://discord.gg/N4YnrjjcW7) or the [community page](https://openformosa.com/community/)
- Bugs and ideas: [Issues](../../issues)
- Pull requests: read [CONTRIBUTING.md](CONTRIBUTING.md) first
- General contact: <hello@openformosa.com>
- Security: <security@openformosa.com> (please do not open a public issue)
- Code of conduct: [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md); report to <conduct@openformosa.com>

## License

Code and documentation in this repository are released under the [Apache License 2.0](LICENSE), © 2026 OpenFormosa contributors.

Model weights are also released under the Apache License 2.0.

The CAM++ speaker model, the watermark component, the CMU Pronouncing Dictionary, the Montreal Forced Aligner Mandarin dictionary and code, and the open-data file of the Ministry of Education's 臺灣台語常用詞辭典 (CC BY-ND 3.0 TW) are not covered by this license. They follow their original terms. See [NOTICE.md](NOTICE.md).

## Acknowledgements

See the [acknowledgements on the OpenFormosa website](https://openformosa.com/community/#thanks).

## Citation

```bibtex
@misc{openformosabluemagpiev22026,
  title  = {BlueMagpie-TTS V2: Controllable Text-to-Speech for Taiwan Mandarin and Taigi},
  author = {{OpenFormosa contributors}},
  year   = {2026},
  url    = {https://github.com/OpenFormosa/BlueMagpie-TTS-v2}
}
```
