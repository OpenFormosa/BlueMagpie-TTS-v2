# Run locally in a container

The CPU image bundles Linux CPython 3.12, Pynini and the release's main Python dependencies. It does not use the Python installed on your Mac. It also does not contain the gated weights, Hugging Face credentials or output audio.

## Choose a container engine

From the BlueMagpie-TTS-v2 checkout, choose one of these shell functions:

```sh
# macOS with OrbStack running:
ctr() { docker --context orbstack "$@"; }

# Alternatively, with Podman running:
# ctr() { podman "$@"; }
```

OrbStack supplies the Docker engine for the first command. Podman uses its own engine; on macOS, run `podman machine start` before using the second command (initialize a machine with `podman machine init` only if you don't have one). The same `Dockerfile` is used for both. On Apple Silicon, use the native Linux ARM64 build rather than forcing AMD64 emulation.

```sh
ctr build -t bluemagpie-tts-v2:local .
ctr run --rm bluemagpie-tts-v2:local --help
```

The build needs network access to download the public base image, conda-forge and Python packages, and the two word-segmentation archives. No Hugging Face login is needed for the build.

## Prepare the model files

Keep the model files and WAVs outside the Git checkout. Set `BLUEMAGPIE_DATA_DIR` if you prefer a different host directory.

```sh
DATA_DIR="${BLUEMAGPIE_DATA_DIR:-$HOME/.local/share/openformosa/bluemagpie-tts-v2}"
mkdir -p "$DATA_DIR/assets" "$DATA_DIR/out"
```

If you already have the bundles from `scripts/download_assets.py`, **reuse them**: put `BlueMagpie-TTS-v2/` and `barbet-1b-structured-sft/` under `$DATA_DIR/assets/` and skip the download below. Keep Barbet's `resolved_commit.txt`, which the download script writes.

Otherwise, request access to `OpenFormosa/BlueMagpie-TTS-v2` on Hugging Face. Then run the Hub CLI and download script inside the image. The `bluemagpie-v2-hf` volume stores the CLI login separately from the image and the model files. Reserve about 5 GB for both model bundles, in addition to the image.

```sh
ctr run --rm -it \
  -v bluemagpie-v2-hf:/hf-cache \
  bluemagpie-tts-v2:local hf auth login

ctr run --rm \
  -v bluemagpie-v2-hf:/hf-cache \
  -v "$DATA_DIR/assets:/assets" \
  bluemagpie-tts-v2:local download-assets
```

`download-assets` uses the repository's normal download script, including its pinned Barbet revision. Do not put a token in the Dockerfile or pass one as a build argument.

## Synthesize offline

Mount weights read-only and mount a writable output directory. There is no need to mount the login volume for inference. Table links are created in the container's copy of the code, not in your checkout.

```sh
DATA_DIR="${BLUEMAGPIE_DATA_DIR:-$HOME/.local/share/openformosa/bluemagpie-tts-v2}"
mkdir -p "$DATA_DIR/out"
ctr run --rm --network none \
  -v "$DATA_DIR/assets:/assets:ro" \
  -v "$DATA_DIR/out:/out" \
  bluemagpie-tts-v2:local \
  '出門的時候記得順便把垃圾拿去丟。' -o /out/container-mandarin.wav

ctr run --rm --network none \
  -v "$DATA_DIR/assets:/assets:ro" \
  -v "$DATA_DIR/out:/out" \
  bluemagpie-tts-v2:local \
  '[台語]阮阿母逐日去菜市仔買雞肉。' -o /out/container-taigi.wav
```

The WAVs appear in `$DATA_DIR/out/` on the host. The image defaults to `--device cpu`; this setup does not expose the Apple GPU to PyTorch. Other flags are the same as in [the synthesis CLI](inference.md#command-line). For a broader check, replace the text and `-o` arguments with `smoke`; the existing release smoke test writes its samples and `items.json` under `$DATA_DIR/out/smoke/`.
