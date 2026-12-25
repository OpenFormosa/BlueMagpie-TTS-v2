# Evaluation sentences

Two sets of sentences written for the release test, neither of them used in training, and two sets for tones.

| File | Sentences | Content |
|---|---:|---|
| `zh_tw_300.txt` | 300 | Taiwan Mandarin, one sentence per line |
| `cs_100.txt` | 100 | Mandarin with English words (163 English words in total) |
| `tone_words.tsv` | 307 | words of `renderer-v5/word_tones.tsv` in a sentence, with the tone to listen for. `own_*`: written for this test, `cv_*`: Common Voice sentences (CC0), `zh_*` and `cs_*`: lines of the two sets above |
| `tone_rules.tsv` | 240 | Common Voice sentences (CC0) in which a tone rule of the front end applies, with the character, the tone to listen for and the tone the front end gave before |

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
| Taiwan Mandarin, character error rate | 1.06 % | 0.74 to 1.41 % |
| Same sentences, `rate=0.75` (measured speed 0.76×) | 1.08 % | 0.76 to 1.46 % |
| Same sentences, `rate=1.6` (measured speed 1.53×) | 1.64 % | 1.18 to 2.10 % |
| Code-switching, error rate | 2.64 % | 1.53 to 3.91 % |
| Code-switching, English-word accuracy | 89.6 % | 84.6 to 94.1 % |
| Voice cloning, speaker similarity (100 outputs) | 0.609 | 0.579 to 0.636 |

Measured on 2026-12-25 with the weights of 2026-12-24, on a Mac with `Engine(device='mps', mlx=True)`. The engine repairs
pitch breaks by default ([docs/inference.md](../docs/inference.md)), and these numbers include that. The starting noise
depends on the device, so other machines give slightly different numbers. Measured speed is the total length at rate 1
divided by the total length at that rate. Results published before this date came from the earlier weights on another
machine. In that release `rate` was also applied twice with the default voice, so its "1.6×" was about 2× and the two
speed rows cannot be compared.

The new weights, the repair of pitch breaks and the tones of the front end against the earlier release, on the same machine with
the same sentences and seeds ([UTMOS](https://github.com/sarulab-speech/UTMOS22), an automatic naturalness score from 1 to 5):

| Test | Earlier | 2026-12-24 | 2026-12-25 | Last against earlier, 95 % CI |
|---|---:|---:|---:|---|
| UTMOS, Taiwan Mandarin (300) | 3.43 | 3.69 | 3.71 | +0.24 to +0.32 |
| UTMOS, code-switching (100) | 3.34 | 3.74 | 3.77 | +0.36 to +0.50 |
| Taiwan Mandarin, character error rate | 1.03 % | 1.03 % | 1.06 % | −0.20 to +0.28 points |
| Code-switching, error rate | 4.01 % | 3.46 % | 2.64 % | −2.83 to −0.09 points |

Between 2026-12-24 and 2026-12-25 the tones of the front end and the repair of pitch breaks changed, and none of these four
results moved significantly. Speech became 3 to 4 % longer: the timing model gives the corrected syllables more time (see below).

The first version of the repair (only steps between two 5 ms frames, up to 3 new renderings) changed UTMOS by +0.02 to
+0.05 on Taiwan Mandarin and by +0.03 to +0.08 on code-switching, against no repair with the same weights. The second
version (2026-12-24) also looked for jumps within 20 ms and rendered up to 6 times more. This moved the mean UTMOS by less than
0.01. The present version (2026-12-25) also looks at a finer pitch track. With the same front end and the same 400 sentences it
moved the mean UTMOS by −0.002 (−0.014 to +0.010) and +0.009 (−0.010 to +0.031). It changed the errors on Taiwan Mandarin from
43 to 42, and on code-switching from 27 to 29 of 1,097 tokens (0.00 to +0.46 points). In one sentence the recognizer now hears
"every" in place of "error".

Every error rate also counts the recognizer's own mistakes. The most common errors in this run were homophones
(她 / 他) and hyphenated English words such as Wi-Fi, which the recognizer writes differently from the reference.

## Tones of single words (`tone_words.tsv`)

The front end reads words with the tones of `renderer-v5/word_tones.tsv` (about 2,600 words when this was measured). This set
checks that the voice then says these tones. Each line has the word, the position of the character in the sentence, its tone in Taiwan and the tone the front
end gave before. The same sentences and seeds, before and after, with the setup of the results above but without the finer pitch
track, which came later the same day:

| | Before | With the list | Difference, 95 % CI |
|---|---:|---:|---:|
| Heard with the tone in Taiwan rather than the earlier one (232 words) | 81.7 % | 92.7 % | +6.2 to +16.0 points |
| UTMOS (307 sentences) | 3.680 | 3.697 | −0.011 to +0.045 |
| Recognition errors, BlackBear-ASR (307 sentences) | 1.89 % | 1.41 % | −1.01 to 0.00 points |

A small classifier hears the tone from Praat's pitch curve of the syllable and its neighbors. It was trained on other words
of the same clips, tested on sentences it had not seen, and is right for 81 % of syllables out of four tones. So a single
word can be judged wrongly, and only the averages count. Nobody has listened to this set yet.

## Tone rules (`tone_rules.tsv`)

Two rules in `Frontend.spoken_tones` correct the tones of all other text:

1. A character never gets a tone that it does not have in Taiwan (`renderer-v5/char_tones.tsv`), for example 會 with a third tone.
2. 不, 一 and a third tone before another third tone are written with the tone that is spoken (tone sandhi).

In 4,000 other Common Voice sentences, 2.8 % of the characters had a tone that two word tables from Taiwan do not list for them. With
the first rule it is 0.6 %. The same tables are the source of the rule, so this only shows how often it applies. The second
rule had no counterpart before: the training labels hold the dictionary tones. In the two release sets the rules change the tone of
12 % of the syllables, in 294 of the 400 sentences.

What is heard, with the setup and the classifier of the section above (82 % right on sentences it had not seen). The finer pitch
track does not flatten the tones: in 765 syllables with a fourth tone the voice falls by 3.98 semitones with it and by 3.97 without.

| Heard with the intended tone | Syllables | Before | With the rules | Difference, 95 % CI |
|---|---:|---:|---:|---:|
| All changed syllables | 355 | 49 % | 69 % | +14 to +26 points |
| Words of one character (會, 要, 有 ...) | 66 | 70 % | 82 % | 0 to +24 points |
| Characters in longer words | 50 | 52 % | 76 % | +10 to +39 points |
| 一 before a first, second or third tone | 39 | 33 % | 79 % | +27 to +65 points |
| 一 before a fourth tone | 31 | 42 % | 42 % | −23 to +23 points |
| 不 before a fourth tone | 29 | 34 % | 55 % | 0 to +45 points |
| Third tone before a third tone, same word | 93 | 49 % | 62 % | +1 to +24 points |
| Third tone before a third tone, next word | 47 | 43 % | 74 % | +13 to +51 points |
| Syllables whose tone the rules do not change | 1,272 | 81 % | 84 % | 0 to +5 points |

On these 240 sentences UTMOS went from 3.619 to 3.623 (−0.033 to +0.038) and the BlackBear-ASR error rate from 2.9 % to 3.1 %
(−0.4 to +0.8 points). The changed syllables became about 29 ms longer: with the earlier labels 一 and 不 were often too short
for a clear tone. Nobody has listened to this set yet.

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
