# Notices

BlueMagpie-TTS V2. Code, documentation and weights: Apache License 2.0 (`LICENSE`).
The weights and the frozen text encoder are downloaded separately (`scripts/download_assets.py`).

| Component | Where | Use | License |
|---|---|---|---|
| Barbet 1B structured SFT (`OpenFormosa/barbet-1b-structured-sft`) | downloaded by `scripts/download_assets.py` | frozen text encoder | Apache-2.0 |
| CAM++ speaker verification model (3D-Speaker project): the ONNX file distributed with FunAudioLLM/CosyVoice, unchanged (sha256 `a6ac6a63997761ae2997373e2ee1c47040854b4b759ea41ec48e4e42df0f4d73`) | weights `third_party/campplus.onnx` | speaker embedding input; also scores voice similarity in `eval/` | Apache-2.0 |
| CMU Pronouncing Dictionary | weights `third_party/cmudict.dict` | English lexicon | BSD-2-Clause |
| Montreal Forced Aligner Mandarin dictionary `mandarin_taiwan_mfa` and G2P model | weights `third_party/mfa_mandarin/` | Mandarin readings of words | CC BY 4.0 (see its `ATTRIBUTION.md`) |
| Phrase readings of McBopomofo (`BPMFMappings.txt`), checked against the phrase table of libchewing-data (`tsi.csv`) | `renderer-v5/word_tones.tsv`, `renderer-v5/char_tones.tsv` | tones of about 2,700 Mandarin words (words on which both tables agree, and a few dozen everyday readings such as 媽媽), and the tones that each character has in the two tables | MIT (McBopomofo); LGPL-2.1-or-later (libchewing-data, used as a check and to order the tones of a character by frequency) |
| Montreal Forced Aligner 3.4.3: `PhonetisaurusRewriter`, `ChineseTokenizer` (copied) | `renderer-v5/mfa_lite/` | text front end without Kaldi | MIT |
| Pynini (with OpenFst), spacy-pkuseg, dragonmapper, hanziconv | main environment (`requirements.txt`) | text front end | their own licenses |
| Montreal Forced Aligner, Kaldi | fine-tuning environment (`environment-frontend.yml`) | forced alignment for fine-tuning | their own licenses |
| 教育部《臺灣台語常用詞辭典》(Ministry of Education, Taiwan), open-data file `kautian.ods`, edition of 2026-12-06, unchanged | weights `tables/kautian.ods` | place accents for Taiwanese: `scripts/install_assets.py` builds `nan/models/accent_regions.json` from it on the user's machine; that table is not distributed | CC BY-ND 3.0 TW, <https://sutian.moe.edu.tw> |
| AudioSeal (Meta) | weights `watermark/generator.pth`, package `audioseal` | watermark on every output (to have a clip checked, e-mail it to hello@openformosa.com) | MIT (code and weights) |
| PyTorch, Transformers, ONNX Runtime and the other packages of `requirements.txt` | main environment | runtime | their own licenses |

Which 3D-Speaker checkpoint the CAM++ ONNX file was exported from is not stated upstream.

Part of the readings and words in `tables/han2tl.json`, `tables/tl_words.json` and `tables/tailo_syllables.json` come
from 教育部《臺灣台語常用詞辭典》.

Every other weight file was trained from scratch by the OpenFormosa community.
