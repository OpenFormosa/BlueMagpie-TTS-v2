#!/usr/bin/env bash
# Install or update the BlueMagpie-TTS V2 demo on an Ubuntu host (GPU or CPU). Safe to run again: it only adds what is
# missing and restarts the demo. Nothing on the host is needed except this script and /etc/bluemagpie-tts-demo.env.
#
#   sudo cp demo.env.example /etc/bluemagpie-tts-demo.env && sudo chmod 600 /etc/bluemagpie-tts-demo.env   # then fill it in
#   curl -fsSL https://raw.githubusercontent.com/OpenFormosa/BlueMagpie-TTS-v2/main/deploy/demo/install.sh | sudo bash
#   sudo bash install.sh <git-ref>     # pin a branch, tag or commit (default: main)
#   sudo bash install.sh --local       # use the code already copied to /opt/bluemagpie-tts-demo/src (no git; see README)
set -euo pipefail

REF="${1:-main}"
REPO="https://github.com/OpenFormosa/BlueMagpie-TTS-v2.git"
APP=/opt/bluemagpie-tts-demo
ENV_FILE=/etc/bluemagpie-tts-demo.env
USER_NAME=bluemagpie
PORT=8002
BUNDLE_REPO=OpenFormosa/BlueMagpie-TTS-v2
TEXT_LM=OpenFormosa/barbet-1b-structured-sft
TEXT_LM_COMMIT=25f6d3f1b6e0ce24e14c6f57ea12fc5d461df521    # the text encoder the renderer was trained with; the loader checks it

say() { printf '\n== %s\n' "$*"; }
[ "$(id -u)" -eq 0 ] || { echo "run with sudo"; exit 1; }
[ -f "$ENV_FILE" ] || { echo "missing $ENV_FILE (copy demo.env.example and fill it in)"; exit 1; }
chmod 600 "$ENV_FILE"
set -a; . "$ENV_FILE"; set +a
DEVICE="${TTS_DEVICE:-cuda}"
MISSING=()

say "system packages"
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq git curl ca-certificates strace >/dev/null
[ "$DEVICE" = cpu ] || nvidia-smi --query-gpu=name,memory.total,memory.used,driver_version --format=csv,noheader

say "service user"
id "$USER_NAME" >/dev/null 2>&1 || useradd --system --create-home --home-dir "$APP" --shell /usr/sbin/nologin "$USER_NAME"
install -d -o "$USER_NAME" -g "$USER_NAME" "$APP" "$APP/assets" "$APP/pkuseg"
cd "$APP"           # the service user runs uv from here; it cannot read the caller's working directory (uv.toml lookup)

say "uv and Python 3.12"
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=/usr/local/bin UV_NO_MODIFY_PATH=1 sh
export UV_CACHE_DIR="$APP/.cache/uv" UV_PYTHON_INSTALL_DIR="$APP/.python"
as_app() { sudo -u "$USER_NAME" -H env UV_CACHE_DIR="$UV_CACHE_DIR" UV_PYTHON_INSTALL_DIR="$UV_PYTHON_INSTALL_DIR" "$@"; }

say "code"
if [ "$REF" = --local ]; then
  [ -f "$APP/src/renderer-v5/engine.py" ] || { echo "--local: no code in $APP/src (see README)"; exit 1; }
  chown -R "$USER_NAME:$USER_NAME" "$APP/src"
  echo "using the code already in $APP/src"
elif [ -d "$APP/src/.git" ]; then
  as_app git -C "$APP/src" fetch -q origin "$REF"
  as_app git -C "$APP/src" checkout -q --force FETCH_HEAD
  as_app git -C "$APP/src" log -1 --oneline
elif [ -e "$APP/src" ]; then
  echo "$APP/src exists but is not a git checkout: run 'sudo bash install.sh --local' to use it"; exit 1
else
  as_app git clone -q "$REPO" "$APP/src"
  as_app git -C "$APP/src" fetch -q origin "$REF"
  as_app git -C "$APP/src" checkout -q --force FETCH_HEAD
  as_app git -C "$APP/src" log -1 --oneline
fi

say "Python environment"
[ -x "$APP/venv/bin/python" ] || as_app uv venv -q --python 3.12 "$APP/venv"
# PyTorch build: the newest CUDA build the driver supports (TTS_TORCH_INDEX overrides), or the CPU build.
if [ -n "${TTS_TORCH_INDEX:-}" ]; then
  INDEX="$TTS_TORCH_INDEX"
elif [ "$DEVICE" = cpu ]; then
  INDEX=https://download.pytorch.org/whl/cpu
else
  DRV="$(nvidia-smi | grep -o 'CUDA Version: [0-9]*\.[0-9]*' | awk '{split($3, v, "."); print v[1] * 100 + v[2]}')"
  if   [ "${DRV:-0}" -ge 1300 ]; then INDEX=https://download.pytorch.org/whl/cu130
  elif [ "${DRV:-0}" -ge 1208 ]; then INDEX=https://download.pytorch.org/whl/cu128
  elif [ "${DRV:-0}" -ge 1206 ]; then INDEX=https://download.pytorch.org/whl/cu126
  else echo "the NVIDIA driver supports CUDA ${DRV:-?} (x100); need 12.6 or newer, or set TTS_DEVICE=cpu"; exit 1; fi
fi
echo "PyTorch from $INDEX"
# The versions of the release test (requirements.txt). torch is pinned so no later step can replace it.
# The text front end (pynini, spacy-pkuseg, dragonmapper, hanziconv) runs in this same environment.
printf 'torch==2.11.0\ntorchaudio==2.11.0\n' > "$APP/constraints.txt"
as_app uv pip install -q --python "$APP/venv/bin/python" torch==2.11.0 torchaudio==2.11.0 --index-url "$INDEX"
as_app uv pip install -q --python "$APP/venv/bin/python" -c "$APP/constraints.txt" \
  numpy==2.4.3 scipy==1.18.1 soundfile==0.14.0 soxr==1.1.0 safetensors==0.8.0 transformers==5.24.1 tokenizers==0.23.3 \
  huggingface_hub==2.5.0 jinja2==3.1.6 onnxruntime==1.32.0 einops==0.8.2 pyyaml audioseal==0.2.1 \
  pynini==2.1.7 spacy-pkuseg==1.0.2 dragonmapper==0.3.0 hanziconv==0.3.2 \
  fastapi==0.165.0 "uvicorn[standard]==0.55.0" httpx
as_app "$APP/venv/bin/python" -c "import torch, audioseal, onnxruntime, transformers; print('torch', torch.__version__, '| CUDA', torch.cuda.is_available())"
if [ "$DEVICE" != cpu ]; then
  as_app "$APP/venv/bin/python" -c "import torch; assert torch.cuda.is_available(), 'CUDA not visible to torch'; print(torch.cuda.get_device_name(0))"
fi

say "text front end"
# The word segmenter downloads its models on first use; do it now, so the server never downloads anything.
as_app env PKUSEG_HOME="$APP/pkuseg" "$APP/venv/bin/python" -c \
  "import pynini, pywrapfst, dragonmapper.hanzi, hanziconv, spacy_pkuseg; spacy_pkuseg.pkuseg(postag=True); print('front end OK')"

say "model weights"
B="$APP/assets/BlueMagpie-TTS-v2"
T="$APP/assets/barbet-1b-structured-sft"
if [ ! -f "$T/resolved_commit.txt" ] || [ "$(cat "$T/resolved_commit.txt")" != "$TEXT_LM_COMMIT" ]; then
  as_app env HF_HUB_DISABLE_TELEMETRY=1 "$APP/venv/bin/python" - "$T" "$TEXT_LM" "$TEXT_LM_COMMIT" <<'PY'
import sys
from pathlib import Path
from huggingface_hub import snapshot_download
folder, repo, commit = sys.argv[1:4]
snapshot_download(repo, revision=commit, local_dir=folder)          # public; pinned to the commit the renderer was trained with
(Path(folder) / 'resolved_commit.txt').write_text(commit + '\n')
print('text encoder in', folder)
PY
fi
if [ -n "${HF_TOKEN:-}" ]; then
  as_app env HF_TOKEN="$HF_TOKEN" HF_HUB_DISABLE_TELEMETRY=1 "$APP/venv/bin/python" - "$B" "$BUNDLE_REPO" <<'PY'
import os, sys
from huggingface_hub import snapshot_download
print('weights in', snapshot_download(sys.argv[2], local_dir=sys.argv[1], token=os.environ['HF_TOKEN']))
PY
elif [ -f "$B/renderer.safetensors" ]; then
  echo "HF_TOKEN is empty; keeping the weights already in $B"
else
  MISSING+=("model weights: set HF_TOKEN, or copy them into $B from a computer that can download them (see README)")
fi
if [ -f "$B/renderer.safetensors" ]; then
  chown -R "$USER_NAME:$USER_NAME" "$B"
  if [ -f "$B/SHA256SUMS" ]; then
    (cd "$B" && sha256sum --quiet -c SHA256SUMS) || { echo "the weights in $B do not match SHA256SUMS"; exit 1; }
    echo "weights match SHA256SUMS"
  fi
  as_app "$APP/venv/bin/python" "$APP/src/scripts/install_assets.py" --bundle "$B"        # links the small tables into the code
fi
[ -n "${TTS_TURNSTILE_SITEKEY:-}" ] || MISSING+=("TTS_TURNSTILE_SITEKEY (no bot check; see README for pre-clearance)")

say "services"
if [ -d /run/systemd/system ]; then
  cat > /etc/systemd/system/bluemagpie-tts-demo.service <<EOF
[Unit]
Description=BlueMagpie-TTS V2 public demo
After=network-online.target
Wants=network-online.target

[Service]
User=$USER_NAME
WorkingDirectory=$APP/src
EnvironmentFile=$ENV_FILE
UnsetEnvironment=HF_TOKEN CF_TUNNEL_TOKEN
Environment=HOME=$APP
Environment=TTS_CODE=$APP/src
Environment=TTS_TRUST_CF=1
Environment=AF_BUNDLE=$B
Environment=AF_TEXT_LM=$T
Environment=AF_FRONTEND_PYTHON=$APP/venv/bin/python
Environment=PKUSEG_HOME=$APP/pkuseg
Environment=PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
ExecStart=$APP/venv/bin/uvicorn server:app --app-dir $APP/src/deploy/demo --host 127.0.0.1 --port $PORT --ws-ping-interval 20 --no-server-header --no-access-log --no-proxy-headers --log-level warning
Restart=always
RestartSec=5
NoNewPrivileges=true
ProtectSystem=strict
ReadWritePaths=$APP
PrivateTmp=true

[Install]
WantedBy=multi-user.target
EOF
  systemctl daemon-reload
  systemctl enable -q bluemagpie-tts-demo.service
  if [ -f "$B/renderer.safetensors" ]; then systemctl restart bluemagpie-tts-demo.service; else echo "not starting the demo: no weights yet"; fi
else
  # No systemd (for example a container): start.sh runs the demo under keep.sh, which restarts it if it exits.
  echo "no systemd on this host: using $APP/src/deploy/demo/start.sh"
  bash "$APP/src/deploy/demo/start.sh" demo
fi

say "Cloudflare Tunnel"
if [ -f /etc/cloudflared-tts/config.yml ] || [ -n "${CF_TUNNEL_TOKEN:-}" ]; then
  if [ -d /run/systemd/system ] && systemctl cat cloudflared-tts.service >/dev/null 2>&1; then
    systemctl restart cloudflared-tts.service
  else
    command -v cloudflared >/dev/null || { curl -fsSL -o /tmp/cloudflared.deb https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64.deb && dpkg -i /tmp/cloudflared.deb >/dev/null && rm -f /tmp/cloudflared.deb; }
    bash "$APP/src/deploy/demo/start.sh" tunnel
  fi
else
  MISSING+=("Cloudflare Tunnel: run 'sudo bash $APP/src/deploy/demo/tunnel.sh' (browser login, no token), or set CF_TUNNEL_TOKEN")
fi

if [ ${#MISSING[@]} -gt 0 ]; then
  say "still missing"; printf ' - %s\n' "${MISSING[@]}"
  echo "fill them in, then run this script again"
fi
[ -f "$B/renderer.safetensors" ] || exit 0

say "waiting for the model (loading and warm-up take a few minutes)"
for _ in $(seq 1 120); do
  if curl -fsS "http://127.0.0.1:$PORT/healthz" >/dev/null 2>&1; then break; fi
  sleep 5
done
curl -fsS "http://127.0.0.1:$PORT/api/status" && echo
if [ -d /run/systemd/system ]; then echo "logs: journalctl -u bluemagpie-tts-demo -f"
else echo "logs: $APP/run/demo.log (after a host restart: sudo bash $APP/src/deploy/demo/start.sh)"; fi
