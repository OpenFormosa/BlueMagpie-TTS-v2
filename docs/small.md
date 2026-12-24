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

## Limits

- Not checked by listeners. The numbers above come from recognizers and a speaker encoder.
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

- **Text encoder.** It holds 64 % of the parameters. Keeping only the word embedding made more reading errors. Twelve
  blocks were not measurably worse than 29. The renderer expects the states of the last block, so a linear map takes
  the output of block 12 there. It is fitted on the output of the shortened encoder itself.
  A second map serves voice descriptions: with the first one alone, some descriptions of women came out as men's voices.
- **Renderer.** Removing blocks breaks it: without a third of them the error rate went from 4.8 % to 16.3 % (24
  sentences). 8-bit weights and 4 steps did not change it measurably. A smaller renderer has to be trained.
- **8 bits.** The linear layers of the renderer and the VAE also compute in 8 bits on a CPU. The text encoder does not: a
  few channels of its hidden states are far larger than the rest, and an 8-bit input moved the states of block 12 by
  35 %. With 8-bit weights and bfloat16 arithmetic they move by 2 %.
