"""Commands for the local CPU image; credentials and model files stay on mounts."""

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run_python(script, *args):
    os.execv(sys.executable, [sys.executable, str(ROOT / script), *args])


def link_assets():
    bundle = Path(os.environ["AF_BUNDLE"])
    text_lm = Path(os.environ["AF_TEXT_LM"])
    required = (bundle / "renderer.safetensors", text_lm / "resolved_commit.txt")
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise SystemExit(
            "Model assets are missing: " + ", ".join(missing) + "\n"
            "Mount the project's populated assets directory at /assets, or run "
            "the container's download-assets command first. See docs/container.md."
        )
    # Links are created in the container's copy of the source, not on the host mount.
    subprocess.run(
        [sys.executable, str(ROOT / "scripts/install_assets.py"), "--bundle", str(bundle)],
        check=True,
    )


def main(args):
    mode = args[0] if args else "--help"
    if mode == "hf":
        os.execvp("hf", ["hf", *args[1:]])
    if mode == "download-assets":
        run_python("scripts/download_assets.py", "--dir", "/assets", *args[1:])
    synth_defaults = ("--device", "cpu", "--out", "/out/out.wav", "--outdir", "/out")
    if mode in {"--help", "-h"}:
        print("Local CPU image commands: hf ..., download-assets, smoke [OUTPUT_DIR], or synthesis arguments.", flush=True)
        run_python("scripts/synth.py", *synth_defaults, "--help")
    if mode == "smoke" and len(args) > 2:
        raise SystemExit("Usage: smoke [OUTPUT_DIR]")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    link_assets()
    if mode == "smoke":
        run_python("release/smoke.py", args[1] if len(args) > 1 else "/out/smoke", "--device", "cpu")
    run_python("scripts/synth.py", *synth_defaults, *args)


if __name__ == "__main__":
    main(sys.argv[1:])
