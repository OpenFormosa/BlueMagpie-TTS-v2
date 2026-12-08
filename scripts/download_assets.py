#!/usr/bin/env python3
"""download_assets.py [--bundle-repo ID] [--dir assets]: fetch the weight bundle and the frozen text encoder from the Hugging Face Hub
into assets/ (assets/BlueMagpie-TTS-v2, assets/barbet-1b-structured-sft), then link the tables into the source tree (install_assets.py).
The text encoder is pinned to the commit the renderer was trained with."""
import argparse, subprocess, sys
from pathlib import Path
from huggingface_hub import snapshot_download
REPO = Path(__file__).resolve().parents[1]
TEXT_LM, TEXT_LM_COMMIT = 'OpenFormosa/barbet-1b-structured-sft', '25f6d3f1b6e0ce24e14c6f57ea12fc5d461df521'
if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--bundle-repo', default='OpenFormosa/BlueMagpie-TTS-v2'); ap.add_argument('--dir', default=str(REPO / 'assets')); a = ap.parse_args(); d = Path(a.dir)
    snapshot_download(TEXT_LM, revision=TEXT_LM_COMMIT, local_dir=d / 'barbet-1b-structured-sft')
    (d / 'barbet-1b-structured-sft' / 'resolved_commit.txt').write_text(TEXT_LM_COMMIT + '\n')      # the loader (checkpoint_adapter.validate_release) checks it; the Hub repo has no such file
    snapshot_download(a.bundle_repo, local_dir=d / 'BlueMagpie-TTS-v2')
    subprocess.run([sys.executable, str(REPO / 'scripts/install_assets.py'), '--bundle', str(d / 'BlueMagpie-TTS-v2')], check=True)
    print('assets in', d, '\nexport AF_BUNDLE=' + str(d / 'BlueMagpie-TTS-v2'), 'AF_TEXT_LM=' + str(d / 'barbet-1b-structured-sft'), '(the defaults when assets/ is inside the repository)')
