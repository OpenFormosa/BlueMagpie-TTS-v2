# Small bundle

The small bundle is the same system in 1.42 GB instead of 4.85 GB. It is made from the full bundle by
`scripts/build_small.py`, without training and without recordings. On a CPU it is about 3.5 times as fast.

| Part | Full bundle | Small bundle |
|---|---|---|
| Text encoder | 29 blocks, bfloat16 | the first 12 blocks and one linear map, stored in 8 bits |
| Renderer | float32 | 8-bit weights |
| Acoustic VAE | float32 | 8-bit weights |
| Voice prior | included | left out; one default voice stands in for it |
| Euler steps | 8 | 4 |
| Parameters | 1.74 billion | about 1.13 billion |
| Download | 4.85 GB | 1.42 GB |

## Build and use

```bash
python scripts/build_small.py --text sentences.txt            # -> assets/BlueMagpie-TTS-v2-small
export AF_BUNDLE=assets/BlueMagpie-TTS-v2-small               # leave AF_TEXT_LM unset: the bundle brings its text encoder
python scripts/synth.py "今天天氣很好。" --device cpu -o out.wav
```

`sentences.txt` holds plain sentences, one per line, of the kind that will be spoken: Mandarin, Mandarin with English
words, English. A few thousand lines are enough. They are used to fit the linear map, so leave out the sentences of any
test you want to run afterwards. The build takes 15 to 20 minutes on 4 CPU cores and needs about 8 GB of memory.

In Python nothing changes: `Engine()` recognizes the small bundle by its `small.json`. `steps=None`, the default of
`synth()`, means 4 steps there and 8 steps with the full bundle.

## What it costs

2026-12-24, CPU, one fixed voice for both bundles, seed = line number, the sentences of [eval/](../eval/). The
recognizer is SenseVoice-Small, not the one of [eval/README.md](../eval/README.md), so compare the two columns with each
other and not with the table there. Both columns were measured without the repair of pitch breaks
(`Engine(pitch_retries=0)`). Last column: 95 % interval of small minus full, paired by sentence (10,000 bootstrap
resamples). [UTMOS](https://github.com/sarulab-speech/UTMOS22) is an automatic naturalness score from 1 to 5.

| Test | Full, 8 steps | Small, 4 steps | Small minus full |
|---|---:|---:|---|
| Taiwan Mandarin (300), character error rate | 2.39 % | 2.52 % | −0.23 to +0.48 points |
| Code-switching (100), error rate | 5.20 % | 4.93 % | −1.47 to +0.84 points |
| Code-switching, English-word accuracy | 82.1 % | 84.0 % | −1.9 to +6.0 points |
| UTMOS, Taiwan Mandarin | 3.64 | 3.59 | −0.07 to −0.02 |
| UTMOS, code-switching | 3.67 | 3.58 | −0.14 to −0.03 |
| Voice cloning, speaker similarity (16 clips) | 0.712 | 0.675 | −0.058 to −0.019 |
| Time per second of speech, 4 cores | 1.8 s | 0.51 s | |
| Peak memory while loading and running | 5.4 GB | 3.9 GB | |
| Memory after loading | | about 3 GB | |

Error rates are the same within the noise of this test. The naturalness score and the similarity of cloned voices are a
little lower.

**Voice descriptions** follow the full bundle less closely. We took 16 descriptions that were not used to make the
bundle and compared the voices by their CAM++ embeddings (cosine, same seed in both bundles). Small against full: 0.76.
Full against full with another seed: 0.86. A different description: 0.62. Three of the 16 voices were clearly
different from those of the full bundle. When a description matters, listen, try another seed, and keep the voice you
like (`info['voice']`).

**Readings** were the same in all 400 sentences and in 12 Taiwanese ones. A few short pauses moved (26 of the 400
sentences). The quality of Taiwanese has no score, as for the full bundle ([taiwanese.md](taiwanese.md)).

## Without the language model

`--layers 0` keeps no block of the text encoder. A state is then a linear map of the word embedding of its own token, so it
knows nothing about the words around it. The bundle has about 1.03 GB.

```bash
python scripts/build_small.py --layers 0 --text sentences.txt --styles descriptions.txt --out assets/BlueMagpie-TTS-v2-small0
```

| Test (as above) | Full | 12 blocks | 4 blocks | 0 blocks, `pauses='model'` | 0 blocks, `pauses='punct'` |
|---|---:|---:|---:|---:|---:|
| Taiwan Mandarin (300), character error rate | 2.39 % | 2.52 % | 3.20 % | 2.67 % | 2.77 % |
| Code-switching (100), error rate | 5.20 % | 4.93 % | 5.38 % | 6.30 % | 5.38 % |
| Pauses of the full bundle kept, 121 sentences with punctuation inside | 123 | 121 | 114 | 26 | 121 |
| Pauses inside the other 279 sentences | 26 | 38 | 34 | 54 | 0 |

- **Pauses.** The timing model hears about a comma from the states of the words next to it. Without any block they do not
  carry it, and most pauses are lost. `Engine(pauses='punct')` puts a pause at every punctuation mark inside a text and
  nowhere else. A bundle with 0 blocks uses it by default (`pauses` in `small.json`).
- **Numbers.** Whether 113 is read as a number or digit by digit depends on the words around it: 23 of 30 test sentences
  were right, against 29 with 12 blocks. Write numbers out in characters (一百一十三): then all 30 were right.
- **Voice descriptions** need the language model. The encoder reads from left to right, so the two style vectors of a
  description do not depend on the text. `--styles` stores those of the descriptions you name, computed by the full encoder
  (`styles.safetensors`). Other descriptions go through a linear map, which explains 68 % of the variance of their vectors.
  Even with stored vectors a description slows the speech less: seven tones with one fixed voice made six sentences 4 % longer
  with the full bundle and 5 % with 12 blocks, but under 1 % with none. Use `rate` for that.
- **Speed.** Without the blocks a short sentence (6 to 12 characters) takes 0.97 s instead of 1.02 s on 4 cores
  (`pitch_retries=0`). The renderer and the VAE take nearly all of the time, so the gain is in memory and size, not in speed.

## Pitch breaks

Without the [repair](inference.md) the bundles have about as many pitch breaks as the full one: 2.3 per 10 s of loud
speech in the 300 Mandarin sentences with the full bundle, 2.1 with 12 blocks and 2.1 with none. The repair is on by
default. In the ten clips with the most breaks among a third of the 400 sentences, it took them from 14 to 2 (12
blocks) and from 20 to 0 (none). Four of ten short sentences were rendered a second time with 0 blocks, which took up
to 1.8 s instead of about 1 s on 4 cores. `Engine(pitch_retries=0)` turns it off when the first answer has to come at
a fixed time.

These counts only include jumps from one 5 ms frame to the next. Slower jumps inside vowels are turned into glides in the
waveform afterwards (`pitch_speed`, [docs/inference.md](inference.md)), which costs about 20 ms per second of audio.

## Limits

- Not checked by listeners, with 12 blocks or with none. The numbers above come from recognizers and a speaker encoder.
- Streaming on a CPU is not faster than real time. The blocks of `synth_stream()` are also not sample for sample the output of
  `synth()`, because the 8-bit kernels scale each input by its own range. With the full bundle they are.
- Varied voices without a reference (`no_reference='prior'`, and the default of `synth_stream()`) need the voice prior.
  The small bundle uses its one default voice instead. A reference, a saved voice, a description, and the default
  `no_reference='anchor'` work as before.
- `Engine(mlx=True)` needs the full bundle.
- The 8-bit kernels are for the CPU. On a GPU the weights are expanded to float32 when they are loaded: the download is
  small, the memory of the renderer is not. This path has not been run on a GPU yet.
- Fine-tuning needs the full bundle.

## How it was chosen

- **Text encoder.** It holds 64 % of the parameters. With four blocks there were more reading errors, and with none the
  pauses at commas were lost ([above](#without-the-language-model)). Twelve blocks were not measurably worse than 29. The
  renderer expects the states of the last block, so a linear map takes the output of block 12 there. It is fitted on the
  output of the shortened encoder itself.
  A second map serves voice descriptions: with the first one alone, some descriptions of women came out as men's voices.
- **Renderer.** Removing blocks breaks it: without a third of them the error rate went from 4.8 % to 16.3 % (24
  sentences). 8-bit weights and 4 steps did not change it measurably. A smaller renderer has to be trained.
- **8 bits.** The linear layers of the renderer and the VAE also compute in 8 bits on a CPU. The text encoder does not: a
  few channels of its hidden states are far larger than the rest, and an 8-bit input moved the states of block 12 by
  35 %. With 8-bit weights and bfloat16 arithmetic they move by 2 %.
