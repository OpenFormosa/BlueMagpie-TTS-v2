# Evaluation sentences

Two sets of sentences written for the release test. None of them was used in training.

| File | Sentences | Content |
|---|---:|---|
| `zh_tw_300.txt` | 300 | Taiwan Mandarin, one sentence per line |
| `cs_100.txt` | 100 | Mandarin with English words (163 English words in total) |

## Method

- **Synthesis.** `Engine.synth` with its default arguments and no reference (the default voice); seed = line number.
- **Recognition.** [BlackBear-ASR](https://huggingface.co/OpenFormosa/blackbear-asr) turns the audio back into text.
- **Normalization.** NFKC; punctuation and spaces dropped for Chinese; 臺 mapped to 台 on both sides; Arabic integers in
  the recognizer output written as Chinese numerals; English lower-cased.
- **Metrics.** `zh_tw_300.txt`: character error rate. `cs_100.txt`: error rate with Chinese characters and English
  words as tokens, plus English-word accuracy (reference English words matched in the alignment / all reference
  English words). Rates are pooled over the set (all errors / all reference tokens). 95 % confidence intervals come from
  1,000 bootstrap resamples over sentences.
- **Voice cloning.** One reference clip of 3 to 6 s from each of 50 speakers; two sentences of `zh_tw_300.txt` per
  reference (lines 1 to 100). Cosine similarity between the CAM++ embeddings (the CAM++ model of the weight bundle) of
  the reference and of the output. The reference clips are not redistributed.

## Results of the release weights

| Test | Result | 95 % CI |
|---|---:|---|
| Taiwan Mandarin, character error rate | 1.33 % | 0.94 to 1.79 % |
| Same sentences at 0.75× speed | 1.71 % | |
| Same sentences at 1.6× speed | 9.57 % | |
| Code-switching, error rate | 3.01 % | 1.80 to 4.31 % |
| Code-switching, English-word accuracy | 87.7 % | 82.1 to 93.0 % |
| Voice cloning, speaker similarity (100 outputs) | 0.581 | 0.562 to 0.601 |

Every error rate also counts the recognizer's own mistakes. The most common errors in this run were homophones
(她 / 他) and hyphenated English words such as Wi-Fi, which the recognizer writes differently from the reference.

## Cross-pause pitch reset (`pitch_reset.py`)

`eval/pitch_reset.py` measures F0 discontinuities across internal pauses (for example, comma pauses in multi-clause
sentences) so different sampling / CFG settings and human reference recordings can be compared with the same metric
(see issue #8).

- **Method.** Resamples mono audio to 16 kHz if needed, estimates F0 (70–400 Hz) with YIN (40 ms window, 10 ms hop,
  CMND threshold 0.15, octave-error correction toward the clip median), finds internal quiet runs (`RMS < -35 dB`
  relative to clip peak for at least 120 ms), and computes `12 * log2(median(F0_after) / median(F0_before))` in
  semitones over the 150 ms windows immediately before and after each pause (requiring at least 3 voiced frames per
  side). Natural Mandarin speech exhibits some phrase-boundary pitch reset, so human recordings serve as the target
  baseline rather than zero.
- **Dependencies.** `numpy`, `soundfile`, and `scipy` (for non-16 kHz resampling), all already in `requirements.txt`.

```bash
# Evaluate a directory of wav/mp3/flac clips (synthesized or human reference)
python eval/pitch_reset.py path/to/clips/

# Group A/B variants by the first character of the filename, matching issue #8
python eval/pitch_reset.py path/to/variants/ --ext .mp3 --group-prefix 1

# Machine-readable JSON with per-file pause events
python eval/pitch_reset.py path/to/clips/ --per-file --json

# Built-in synthetic tone verification (16 kHz and 48 kHz)
python eval/pitch_reset.py --self-test
```
