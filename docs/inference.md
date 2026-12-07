# Inference

## Python API

```python
import sys; sys.path.insert(0, 'renderer-v5')
from engine import Engine

eng = Engine(device='cuda:0')        # or 'cpu'
y, info = eng.synth(text, description=None, reference=None, voice=None, seed=0,
                    steps=8, cfg=2.5, rate=1.0, duration=None, fit='auto', no_reference='anchor', tempo=None)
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
| `rate` | global speed factor (> 1 faster) |
| `duration` | exact length of the whole output in seconds |
| `fit` | how speech fills a time window: `'fill'` stretch to the window, `'max'` only compress when too long, `'auto'` fill when the change is under 25 %, otherwise natural speed + silence |

Long text is cut at sentence punctuation into chunks of at most 60 characters (`max_chars`); every chunk is rendered with
the same voice.

### Streaming

```python
for block in eng.synth_stream('今天我們要講的是語音合成，就是讓機器把文字唸出來。', seed=0):
    play(block)                      # float32 blocks at 16 kHz
```

Concatenated, the blocks equal the output of `synth()` with the same arguments and `no_reference='prior'` (the default of
`synth_stream`, because self-anchoring needs a whole first chunk before the first sample), up to floating-point rounding (< 1e-4).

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
                        [--seed 0] [--steps 8] [--cfg 2.5] [--rate 1.0] [--duration 3.0] [--device cpu] [--stream]
python scripts/synth.py -f lines.txt -O outdir/        # one utterance per line
```

## Speed

Measured with the release weights, `synth()`, default arguments (8 flow steps, `no_reference='anchor'`):

| Hardware | Short sentence (3.3 s of speech) | Paragraph of 120 characters (about 27 s) | 200 characters (about 53 s) | Memory |
|---|---:|---:|---:|---|
| one NVIDIA GPU | 2.5 s | 3.0 s | 7.1 s | about 5.3 GB of GPU memory |
| CPU, 12 threads | 8.5 s | 24.7 s | 42.0 s | about 6 GB of RAM |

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

### Apple silicon (MLX)

On a Mac, `Engine(device='mps', mlx=True)` (command line: `--device mps --mlx`) runs the two heaviest parts with
[MLX](https://github.com/ml-explore/mlx) instead of PyTorch MPS ([renderer-v5/mlx_backend.py](../renderer-v5/mlx_backend.py)):

| Part | With `mlx=True` |
|---|---|
| flow (354 M parameters, 2 × 8 calls per chunk) | MLX, float16, with the same restructuring as `fast_flow.py` (per-chunk constants once, conditional and unconditional passes as one batch) |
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
