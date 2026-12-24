# Inference

## Python API

```python
import sys; sys.path.insert(0, 'renderer-v5')
from engine import Engine

eng = Engine(device='cuda:0')        # or 'cpu'
y, info = eng.synth(text, description=None, reference=None, voice=None, seed=0,
                    steps=None, cfg=2.5, rate=1.0, duration=None, fit='auto', no_reference='anchor', tempo=None)
```

`y` is a float32 numpy array at 16 kHz. `info` holds the plan of every chunk, `info['seconds']`, `info['voice']` (the
192-d speaker embedding that was used), `info['voice_source']`, and for Taiwanese input `info['tw_text']` (the written
Taiwanese that was read). When the description of a Taiwanese text names a place (`臺北腔`), `info['place']` is that place
and `info['description']` the description the model was given ([taiwanese.md](taiwanese.md#accent-by-place-地區腔調)).

| Argument | Meaning |
|---|---|
| `reference` | path to 3–10 s of clean speech: zero-shot voice cloning (CAM++ embedding + its tempo) |
| `voice` | a saved embedding (`info['voice']` of an earlier call), for the same voice across calls |
| `no_reference` | voice when neither `reference` nor `voice` is given: `'anchor'` (default; the first chunk is rendered once and its own voice is kept for every chunk — the most stable), `'prior'` (an embedding sampled from the voice prior: varied voices, reproducible by `seed`), `'none'` |
| `seed` | noise seed; same input + same seed = same output |
| `steps` | Euler steps of the flow: `None` (default) = 8, or the setting of the [small bundle](small.md) (4) |
| `rate` | global speed factor (> 1 faster); with the default voice, a seed keeps the same voice at every rate |
| `tempo` | tempo condition of the timing model: `None` (default) = estimated from `reference`, and with no reference not given at all (the model's own average for the voice and description); `(tau, pi)` = speaking tempo and amount of pausing in standard deviations of the training corpus (`tau` > 0 slower, `pi` > 0 more pauses); `'ref'` / `'none'` force either behaviour. `(0, 0)` is the corpus average, which is not the same as giving none (in one test with a voice from the prior, 20 sentences came out about 10 % faster) |
| `duration` | exact length of the whole output in seconds |
| `fit` | how speech fills a time window: `'fill'` stretch to the window, `'max'` only compress when too long, `'auto'` fill when the change is under 25 %, otherwise natural speed + silence |
| `cfg` | guidance of the flow. A number is used at every step. A schedule over the 8 steps is also accepted: `'linear:2.5:1.1'` (2.5 at the first step, 1.1 at the last) or `'interval:2.5:0.25:0.75'` (2.5 on the steps with 0.25 ≤ t < 0.75, none elsewhere) |

Long text is cut at sentence punctuation into chunks of at most 60 characters (`max_chars`); every chunk is rendered with
the same voice.

`Engine(tail_guidance=(1.0, 0.2))`, the default, uses guidance 1.0 instead of `cfg` on the phrase tails: the last
0.2 s of speech before every pause of at least 120 ms and before the end of a chunk, plus the first 0.1 s of that
pause (40 ms ramps at both edges). The rest of the speech keeps `cfg`. At `cfg` 2.5 the tails are more periodic than
read speech, which can sound buzzy (issue #8). On our test sentences this moved the spectral flatness of the last
300 ms from 0.11 to 0.13 (read speech: about 0.17 to 0.19), with the character error rate, DNSMOS and voice
similarity unchanged within noise. `Engine(tail_guidance=None)` (command line `--tail-guidance off`) uses `cfg`
everywhere, which was the default before 2026-12-08. The self-anchoring pass of `no_reference='anchor'` always uses
`cfg` everywhere, so a seed keeps the voice and the timing it had before; only the tails change.

Taiwanese (`[台語]` text) has its own setting, `Engine(tail_guidance_nan=None)`, off by default. A phrase-final
syllable keeps its citation tone, and in our check the tail guidance changed the final F0 slope of 4 of 33
Taiwanese phrase ends (0 of 35 just before the tails). Pass `tail_guidance_nan=(1.0, 0.2)` to use it there too.

`Engine(end_pause=0.3)`, the default, leaves at least 0.3 s of silence after the last word of every chunk. The renderer
puts the release of the last syllable into the silence that follows it. At rate 1 the timing model plans at most 0.3 s
there and often less (0.06 to 0.31 s on 12 test sentences with 2 seeds each); a faster `rate` shortens it further. When
the silence is short, the chunk stops while the last vowel still sounds. On two lines whose planned end was 40 and 50 ms
(another voice, rate 1.2), the loudest point of the last 40 ms went from −23 dB to −58 dB relative to the peak (median
of 16 renders); among the 12 sentences, the one end that was cut went from −38 dB to −62 dB. On the 12 sentences the
character error rate stayed at 1.79%. In 1 of the 16 renders of the two lines, the speech recognizer heard an extra short
syllable at the end.

The last 0.1 s of that silence fades to zero. A silence longer than the one the renderer planned sometimes makes it
start a new sound at the very end (in 5 of 11 lengthened ends, up to −34 dB); the fade removes it and never comes closer
than 0.2 s to the last word. At rate 1.2 the last vowel can run up to 0.18 s into the silence, so the fade may take its
quiet end (at most −33 dB in our check). Neither is applied when a chunk has to fill a time window (`duration=` or a
cue), nor where the text sets that pause itself (`…。{0.5s}`). Long texts get about 0.1 s more between chunks.
`Engine(end_pause=None)` (command line `--end-pause off`) keeps the planned end, as before. Taiwanese has its own
setting, `Engine(end_pause_nan=None)`, off by default. The self-anchoring pass keeps the planned end, so a seed keeps
its voice.

`Engine(pauses='punct')` (command line `--pauses punct`) puts the pauses inside a text at its punctuation marks and nowhere
else. The default, `'model'`, is the plan of the timing model. Use it when the caller cuts the text into short pieces, or
with a [small bundle without the language model](small.md#without-the-language-model), where it is the default.

`Engine(pitch_retries=3)`, the default, listens to every chunk for pitch breaks after it is rendered. A pitch break is a
place in the middle of a loud vowel where the voice jumps by more than 3 semitones from one 5 ms frame to the next; it
sounds like a voice crack ([renderer-v5/pitch_break.py](../renderer-v5/pitch_break.py)). Where there is one, only the
noise from 0.2 s before it to 0.1 s after it is drawn again and the chunk is rendered once more, up to 3 times. The
rendering whose jumps add up to the least is returned. Voice and timing stay the same, and a chunk without a break is the
same to the sample as without the check. With the weights of 2026-12-24, Praat finds 3.1 breaks per 10 s of loud voiced
speech in 93 English sentences without the check and 0.2 with it; people who read the same sentences have 1.1. The count
goes from 2.7 to 0 in 100 code-switched sentences and from 1.7 to 0 in 50 Mandarin ones (people: 3.4 to 4.8).
`info['chunks'][k]['pitch_breaks']` lists the breaks of every rendering of chunk `k`. The check takes about 10 ms per second
of audio on one CPU core, and a new rendering takes one more pass of the flow and the decoder. `Engine(pitch_retries=0)`
(command line `--pitch-retries 0`) turns it off, as before 2026-12-24. The self-anchoring pass is not checked, so a seed
keeps its voice.

`Engine(pitch_speed=100)`, the default, slows down every glide of the pitch that is faster than 100 semitones per second
([renderer-v5/pitch_speed.py](../renderer-v5/pitch_speed.py)). The check above only sees a jump from one 5 ms frame to the
next. What is left can still move by 4 semitones within 20 ms. A person needs at least 124 ms for that
([Xu and Sun, 2002](https://mail.sprosig.org/sp2002/pdf/xu.pdf)), so it sounds like a small voice crack. This repair works
on the finished waveform. It finds the single cycles of the voice, lays them out again so that the pitch changes more slowly
around the same place, and cross-fades them. Every changed stretch starts and ends on a cycle of the original, so the timing
stays the same, and about 93 % of the samples are not touched at all. Per 10 s of loud voiced speech, measured with Praat:

| 93 English sentences | People | No repair | `pitch_retries=3` | and `pitch_speed=100` |
|---|---:|---:|---:|---:|
| the pitch moves by more than 4 semitones within 20 ms | 0.95 | 4.34 | 1.96 | 0.35 |
| the pitch line breaks by more than 3 semitones between two cycles | 1.28 | 4.57 | 2.66 | 1.10 |

The first count goes from 1.94 to 0.32 in 100 Mandarin sentences (people: 1.3) and from 1.91 to 0.34 in 100 code-switched
ones. The pitch range of a sentence stays the same (13.7 and 13.6 semitones in Mandarin), so tones are kept.
`info['chunks'][k]['pitch_slowed']` lists where chunk `k` was changed (seconds, semitones). The repair takes about 20 ms per
second of audio on one CPU core. `Engine(pitch_speed=0)` (command line `--pitch-speed 0`) leaves the waveform as rendered.

`Engine(en_stress='timing')`, the default, gives the primary stress of English words to the timing model only. The
renderer gets the same vowel without the stress mark. With the mark, the renderer pushed stressed English vowels far
above the rest of the voice. In "Hotline" the pitch of "line" reached 366 Hz on a voice that sits near 220 Hz, which
sounds like a voice crack. On 20 test sentences with 2 seeds each, 14.5% of English vowels rose more than 6 semitones
above the median pitch of their sentence; with `'timing'` it was 8.2% (Mandarin vowels: 6.3%). A speech recognizer
found 45 of 60 English words, against 46 of 60 before. Removing the stress everywhere lowered the rate to 6.2% but
misread words such as "Hotline" and "Production", so the timing model keeps it. `Engine(en_stress='both')`
(command line `--en-stress both`) gives the mark to the renderer too, as before 2026-12-20. Mandarin and Taiwanese
are not affected.

A `cfg` schedule uses the step-by-step sampler instead of `fast_flow.py` (below), so `flow_dtype` does not apply to it.

### Streaming

```python
for block in eng.synth_stream('今天我們要講的是語音合成，就是讓機器把文字唸出來。', seed=0):
    play(block)                      # float32 blocks at 16 kHz
```

Concatenated, the blocks are the output of `synth()` with the same arguments and `no_reference='prior'` (the default of
`synth_stream`, because self-anchoring needs a whole first chunk before the first sample). The speech is the same up to
floating-point rounding (< 1e-4), except where the pitch is repaired. At a pitch break `synth()` draws the noise on both
sides of it again, the stream only the noise of the block it is about to send. A glide is slowed down by the same rule, but
the cycles can be cut at another place, and a stretch that reaches over the end of a block leaves with the next one (8 % of
the blocks, at most 0.14 s of audio in our test). In 30 English sentences streamed with `block=20`
(0.4 s), Praat finds 2.9 breaks per 10 s of loud voiced speech without the repair and none with it. 6 % of the blocks were
rendered more than once. Such a block takes 2 to 4 times as long to make. Whether it is still ready in time for live
playback has not been measured. Use a longer `block` or `pitch_retries=1` when the machine has little time to spare.

Each block is watermarked together with the audio around it, so the stream carries the watermark of the whole clip
(samples within about 0.02 of `synth()`), and the last 40 ms of a block leave with the next one.

### Voices

```python
y, info = eng.synth('歡迎收聽今天的節目。', description='沉穩的中年男性，播報新聞的語氣。')
host = info['voice']                                   # keep it (numpy, 192-d)
y2, _ = eng.synth('我們下週同一時間再見。', voice=host)   # same voice
y3, _ = eng.synth('Hello again.', reference='me.wav')  # cloned voice
```

A description and a reference can be combined (the reference sets the voice, the description the style).

Descriptions in training followed this pattern (other wordings also work):

```
說話者聲音：音高中等，音色明亮清晰，咬字清楚，語速適中。說話方式：自然的敘述語氣，語調輕鬆。情緒：愉快。
```

(speaker voice: pitch, timbre, articulation, rate; manner of speaking; emotion).

## Command line

```bash
python scripts/synth.py "文字" -o out.wav [--reference ref.wav] [--description "..."] [--voice v.npy] [--save-voice v.npy]
                        [--seed 0] [--steps 8] [--cfg 2.5 | linear:2.5:1.1] [--tail-guidance 1.0:0.2 | off] [--end-pause 0.3 | off] [--pitch-retries 3] [--rate 1.0] [--duration 3.0] [--device cpu] [--stream]
python scripts/synth.py -f lines.txt -O outdir/        # one utterance per line
```

## Speed

Measured with the release weights, `synth()`, default arguments (8 flow steps, `no_reference='anchor'`):

| Hardware | Short sentence (3.3 s of speech) | Paragraph of 120 characters (about 27 s) | 200 characters (about 53 s) | Memory |
|---|---:|---:|---:|---|
| one NVIDIA GPU | 2.5 s | 3.0 s | 7.1 s | about 5.3 GB of GPU memory |
| CPU, 12 threads | 8.5 s | 24.7 s | 42.0 s | about 6 GB of RAM |

All times in this section were measured without the repair of pitch breaks (`pitch_retries=0`). With it a chunk is rendered
1.4 times (code-switching), 1.5 times (Mandarin) or 1.7 times (English) on average, and 60 sentences on a busy Mac took 1.3
times as long (95 % interval 1.2 to 1.4).

Loading the engine takes 10 s to 1 min (longer the first time, while the files are read from disk). Short sentences
pay a fixed cost: with `no_reference='anchor'` the first chunk is rendered once to fix the voice. Pass `voice=` (a saved
embedding) when you reuse a voice to skip it. The optional Mamba kernels (`requirements.txt`) were not used for these
numbers.

The flow is sampled by [renderer-v5/fast_flow.py](../renderer-v5/fast_flow.py): what does not change over the Euler steps
(the global condition and its per-block projections, the hard / context / known inputs) is computed once per chunk, and
the conditional and unconditional passes of guidance run as one batch. In float32 the latent is the one `model_v2.sample`
gives, to rounding (127 dB SNR, `release/fast_flow_check.py`). `Engine(flow_dtype=torch.float16)` (command line
`--flow-dtype float16`) runs the flow under autocast: faster on a GPU, 62 dB against float32 (`bfloat16`: 42 dB). The
watermark runs on the engine's device, without `torch.compile` (AudioSeal recompiles for every new length, which made
the compiled path slower for speech).

RTX 4090 and Intel Core i7-14700 (28 threads), PyTorch 2.15, default arguments; 20 different sentences, each once after
one warm-up sentence, so every length is new:

| | 20 sentences, median | 91 characters (21 s of speech) | 165 characters (38 s) |
|---|---:|---:|---:|
| RTX 4090, before `fast_flow.py` and the watermark change | 0.59 s | 1.32 s | 2.29 s |
| RTX 4090 | 0.25 s | 0.72 s | 1.10 s |
| RTX 4090, `flow_dtype=torch.float16` | 0.20 s | 0.50 s | 0.76 s |
| CPU, before | 9.2 s | 32.7 s | 49.2 s |
| CPU | 8.0 s | 31.1 s | 48.4 s |

The gain is mostly on the GPU, where the flow's many small calls and the CPU-side watermark dominated; on the CPU the
change is small. The CPU rows were measured while an unrelated training job used the GPU of the same machine.

### Small bundle

[small.md](small.md): the same system in a download of about 1.4 GB, faster on a CPU, made from the full bundle without training.

### Apple silicon (MLX)

On a Mac, `Engine(device='mps', mlx=True)` (command line: `--device mps --mlx`) runs the two heaviest parts with
[MLX](https://github.com/ml-explore/mlx) instead of PyTorch MPS ([renderer-v5/mlx_backend.py](../renderer-v5/mlx_backend.py)):

| Part | With `mlx=True` |
|---|---|
| flow (354 M parameters, 2 × 8 calls per chunk) | MLX, float16, with the same restructuring as `fast_flow.py` (per-chunk constants once, conditional and unconditional passes as one batch; supports per-frame `tail_guidance` and CFG schedules) |
| Barbet text encoder (`Engine.states`) | `barbet.mlx` from [OpenFormosa/Barbet](https://github.com/OpenFormosa/Barbet), bfloat16 like the released weights |

Everything else (front end, timing model, decoder, watermark) is unchanged. The starting noise is still drawn by PyTorch, so
a seed gives the same starting point on both paths. Install the extra packages first:

```bash
pip install mlx "barbet[mlx] @ git+https://github.com/OpenFormosa/Barbet"
python release/mlx_check.py        # parity and speed against PyTorch MPS
```

Mac Studio (M5 Max, 128 GB), PyTorch 2.15, MLX 0.32, default arguments, timed after one warm-up sentence:

| | Short sentence (3.7 s of speech) | 91 characters (21 s) | 165 characters (39 s) | 20 different sentences, median (`release/mlx_check.py`) | Streaming, time to first audio |
|---|---:|---:|---:|---:|---:|
| PyTorch MPS, before `fast_flow.py` | 0.62 s | 2.12 s | 3.35 s | 0.71 s | 0.18 s |
| PyTorch MPS | 0.46 s | 1.70 s | 2.64 s | 0.56 s | 0.17 s |
| `mlx=True` | 0.22 s | 0.68 s | 1.10 s | 0.26 s | 0.15 s |

Parity (`release/mlx_check.py`): the final latent of a 437-frame chunk (same conditions, same noise) differs from the
PyTorch float32 flow by 62 dB SNR with the float16 flow (66 dB in float32, 42 dB in bfloat16); the text-encoder states have
cosine similarity 0.9998 or more with the PyTorch ones. The waveforms are not bit-identical: with `no_reference='anchor'`
the voice comes from the first rendering, so a small difference there carries into the plan of the whole sentence.

`mlx={'flow_quantize': 8}` stores the flow's linear layers in 8 bits (46 dB against float32). It is not faster on an M5 Max,
where the flow is compute-bound at speech lengths, but it halves the flow's memory. 4 bits loses too much (22 dB).

## Reproducibility

The output depends only on the text, the arguments and the seed. `release/same_speech.py <file A> <file B>` compares two
