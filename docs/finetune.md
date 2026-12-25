# Fine-tuning

> **Status.** The training scripts are the ones that trained the release, adapted to start from the bundle and to train
> on your own tables only. Training needs CUDA GPUs (bf16 autocast, NCCL through `torchrun`). From this repository the
> data pipeline has been run end to end on CPU (table preparation, forced alignment, table building, batch loading);
> the training runs themselves have not been repeated from the public tree. The hyperparameters below are those of the
> release stages or starting points, not tuned recipes.

| Goal | You need | Steps |
|---|---|---|
| A voice or domain in Mandarin / English / code-switching | 16 kHz recordings + transcripts | `make_table.py prepare` → `align_cs3.py` → `make_table.py build` → `train_v6.py` |
| More Taiwanese (speakers, styles, data) | recordings + Han text + Tâi-lô | `mfa_nan.py align` → `phone_table.py` → `train_v6.py` |
| Durations for your data | the same tables | `train_timing_v7.py` |
| A new language | recordings + a phonemic transcription | new phone rows, as the 122 Tâi-lô rows were added (outline below) |

Paths below are relative to the repository root; training commands run in `renderer-v6/` through `launch.sh`
(`NPROC` GPUs on one machine; `NNODES`, `NODE_RANK`, `MASTER_ADDR` for several).

## The training table

A table is `renderer-v6/data/<name>.jsonl` with side files; `<name>_val` holds validation rows in the same format.

| File | Content |
|---|---|
| `<name>.jsonl` | one row per utterance (below) |
| `<name>.offsets.npy` | int64 byte offset of every row, length N + 1 |
| `<name>.spk.f16.npy` | N × 192 CAM++ embeddings of every row's own audio |
| `<name>.rec.f32.npy` | N × 17 recording condition (NaN = unspecified) |
| `<name>.en.f32.npy` | N shares of English speech (used by `--cs-en-boost`) |

| Row field | Meaning |
|---|---|
| `record_id` | unique id |
| `text` | the user text the language model reads, including a tag such as `[台語]` |
| `phones` | phone symbols of the renderer's vocabulary in time order; `<silence>` for pauses |
| `intervals` | `[start, end)` of every phone in samples at 16 kHz, covering the whole file |
| `tokens` | for every phone, the index of the prompt token it belongs to (prompt = the text encoder's chat template applied to the user turn `text`); a silence belongs to the token before it |
| `n_tokens` | number of prompt tokens |
| `audio`, `samples` | 16 kHz mono wav (absolute, or relative to `AF_AUDIO_ROOT`) and its length |
| `desc` | voice description used as system prompt (or null) |
| `has_spk` | whether the speaker embedding may be given during training |
| `syl_idx` | Taiwanese rows: syllable index of every phone (-1 for silence) |
| `speaker_id`, `n_en`, `stressed`, `lang`, `split` | bookkeeping |

`scripts/make_table.py` and `nan/phone_table.py` write all of this; they are the reference implementations.

## A. A voice or domain in Mandarin, English or code-switching

```bash
# rows.jsonl, one line per recording (16 kHz mono 16-bit PCM wav, 3-20 s each):
# {"id": "a001", "audio": "/data/me/a001.wav", "text": "今天我們來聊聊 machine learning。", "desc": null, "speaker": "me"}
python scripts/make_table.py prepare rows.jsonl my_voice
renderer-v6/mfa_py.sh align_cs3.py 0 100000000 my_voice --table data/my_voice_src --out aligned --jobs 8
python scripts/make_table.py build my_voice

cd renderer-v6
NPROC=8 bash launch.sh train_v6.py --outdir runs/my-voice --init-v4 ../assets/BlueMagpie-TTS-v2/renderer.safetensors \
    --en-stress --rec --nan-units 200 \
    --n-cs 0 --cs2-name my_voice --n-cs2 16 --batch 16 \
    --lr 2e-5 --lr-new 1e-4 --warmup 200 --schedule const --steps 3000 --save-every 500
```

* The alignment step runs in the fine-tuning environment (`environment-frontend.yml`, full MFA) on CPU: the front end reads each transcript (Mandarin phones,
  English phones with lexical stress, the language-model token of every word) and the bilingual aligner of the bundle
  (`aligners/mfa-cs-a.zip`) times the phones. Rows that the front end cannot read or that do not align cleanly are
  dropped (3 of 24 in our check); the counts are printed.
* The aligner decides when a phone starts and which dictionary pronunciation was said. The tone labels then go through the
  same rules as at inference (tones used in Taiwan, tone changes of 一, 不 and third tones), so the network is trained on the
  labels that it will be given. Tables aligned before 2026-12-25 hold plain dictionary tones: align them again.
* `--en-stress --rec --nan-units 200` recreate the phone table and inputs of the released network and must be given.
  The renderer keeps all 420 unit rows of the checkpoint (`model_v6.build_system_v6`): 200 rows of the unit path that
  the release does not use, then the 122 Tâi-lô rows and the 98 sandhi rows of `nan/tl_phones.py`.
* There is no base corpus here: `--batch` must equal the rows taken from your tables per GPU (`--n-cs2` plus every
  `--more name:rows`), and `--n-cs 0` switches off the built-in code-switch table. To limit forgetting, mix in other
  speech in the same format with `--more other_table:8`.
* Rows carry the CAM++ embedding of their own audio, so the voice is learned as a conditioned voice: at inference give
  `reference=` one of your recordings (or a saved `voice=`).

Use the result:

```python
eng = Engine(renderer='renderer-v6/runs/my-voice/step-003000.pt')
```


## B. Taiwanese

```bash
# rows.jsonl: {"id": "t001", "audio": "/data/tw/t001.wav", "samples": 32032, "han": "一蕊花", "syl": ["tsit8", "lui2", "hue1"]}
#   syl: Tâi-lô syllables with tone digits, one per Han character where possible
renderer-v6/mfa_py.sh ../nan/mfa_nan.py align $PWD/rows.jsonl 0 100000000 $PWD/aligned_tw.jsonl --jobs 8 --name nan-a
python nan/phone_table.py my_tw --rows rows.jsonl --aligned aligned_tw.jsonl --jobs 8

cd renderer-v6
NPROC=8 bash launch.sh train_v6.py --outdir runs/my-tw --init-v4 ../assets/BlueMagpie-TTS-v2/renderer.safetensors \
    --en-stress --rec --nan-units 200 \
    --n-cs 0 --cs2-name my_tw --n-cs2 16 --batch 16 \
    --lr 5e-5 --lr-new 1e-4 --warmup 500 --schedule const --steps 20000 --save-every 2500
```

* `--name nan-a` aligns with the Taiwanese aligner of the bundle (`aligners/mfa-nan-a.zip`, the 122-symbol inventory).
  `mfa_nan.py train $PWD/rows.jsonl --name my-aligner` trains your own (flat start; it needs hours of speech, not
  minutes). `renderer-v6/mfa_py.sh` changes into `renderer-v6/`, so give absolute paths to it.
* The Taiwanese stage of the release used per GPU batch 8 Taiwanese rows, 6 code-switch rows and 2 Mandarin rows, with
  learning rates 5e-5 (network) / 1e-4 (phone embeddings), constant schedule. Without Mandarin rows in the batch,
  watch Mandarin quality (`release/smoke.py`).
* `nan/tl_phones.py` defines the inventory (Tâi-lô syllable → initial, tone-bearing vowel, coda → phone rows
  `nan_u200`–`nan_u321`; the sandhi rows `nan_u322`–`nan_u419` are for a syllable that is not the last of its word).

## C. Duration model

```bash
cd renderer-v6
NPROC=8 bash launch.sh train_timing_v7.py --outdir runs/timing-my --init ../assets/BlueMagpie-TTS-v2/timing_speech.pt --tl \
    --n-cs 0 --cs2-name my_voice --n-cs2 64 --batch 64 --lr 1e-4 --warmup 100 --steps 2000
```

`--tl` selects the vocabulary with the Taiwanese rows (that of the release); keep `--width 384 --layers 6 --heads 6`
(the defaults). The release model was trained with batch 64 (20 code-switch + 16 Taiwanese + 28 Mandarin rows per GPU),
learning rate 2e-4. Use it with `Engine(timing='renderer-v6/runs/timing-my/step-002000.pt')`. 

## D. A new language (outline)

Taiwanese was added to a Mandarin / English renderer this way; the same steps apply to another language:

1. **Inventory.** Map the language's syllables or phonemes to phone symbols, with tones on the vowels if it is tonal
   (`nan/tl_phones.py` is the Taiwanese example). Symbols become new rows of the phone table. The renderer has 200
   unit rows `nan_u000`–`nan_u199` that the release does not use. A checkpoint keeps the rows it has; a larger
   `--nan-units` adds rows after them (`model_v6.build_system_v6`).
2. **Aligner.** Train an MFA acoustic model on transcribed recordings (`nan/mfa_nan.py train` shows how: one word per
   syllable, flat start) and align them.
3. **Table.** Bind every phone to its prompt token (`nan/phone_table.py`), add speaker embeddings.
4. **Training.** Continue the renderer with the new table mixed with existing languages (section B), then the duration
   model with the new vocabulary (`timing_v7.vocabulary_v8` adds the Taiwanese rows; add yours the same way).
5. **Front end.** Text → phones for inference (`nan/tl_front.py` for Taiwanese), and the language tag in `engine.py`.

What we learned (technical report, section 3): initialising new rows from similar phones did not help; giving citation
tones and leaving sandhi to the model worked; an aligner trained on the language itself is worth it.

