#!/usr/bin/env bash
# Start or restart the demo and its Cloudflare Tunnel on a host without systemd. install.sh and tunnel.sh call it.
# Nothing starts these again after the host restarts, so run it once more then:
#   sudo bash /opt/bluemagpie-tts-demo/src/deploy/demo/start.sh          # both
#   sudo bash /opt/bluemagpie-tts-demo/src/deploy/demo/start.sh demo     # only the demo server
#   sudo bash /opt/bluemagpie-tts-demo/src/deploy/demo/start.sh tunnel   # only the tunnel
# A second argument "ensure" starts only what is not running yet and leaves running copies alone.
set -eu
WHAT="${1:-all}"
APP=/opt/bluemagpie-tts-demo
KEEPSH="$APP/src/deploy/demo/keep.sh"
KEEP=(bash "$KEEPSH")
ENSURE=0; [ "${2:-}" = ensure ] && { KEEP+=(ensure); ENSURE=1; }
[ "$(id -u)" -eq 0 ] || { echo "run with sudo"; exit 1; }
set -a; . /etc/bluemagpie-tts-demo.env; set +a

start_demo() {
  local B="$APP/assets/BlueMagpie-TTS-v2" T="$APP/assets/barbet-1b-structured-sft"
  if [ ! -f "$B/renderer.safetensors" ] || [ ! -f "$T/resolved_commit.txt" ]; then
    echo "not starting the demo: weights missing in $APP/assets"; return
  fi
  if [ "$ENSURE" = 1 ] && bash "$KEEPSH" status demo; then
    echo "demo already running (pid $(cat "$APP/run/demo.pid"))"; return
  fi
  if [ "${TTS_DEVICE:-cuda}" != cpu ]; then
    # The GPU is shared with other demos. Stop our own copy first, then start only if there is room, so a full card
    # never makes another demo run out of memory.
    bash "$KEEPSH" stop demo; sleep 3
    local need free idx="${TTS_DEVICE:-cuda:0}"
    idx="${idx#cuda}"; idx="${idx#:}"; idx="${idx:-0}"        # cuda:N -> N ('cuda' means card 0)
    need=$(awk -v g="${TTS_GPU_MEM_GB:-6}" 'BEGIN{printf "%d", g * 1024 + 600}')
    free=$(nvidia-smi --id="$idx" --query-gpu=memory.free --format=csv,noheader,nounits | head -n 1 | tr -d ' ')
    if [ "${free:-0}" -lt "$need" ]; then
      echo "not starting the demo: $free MiB free on the GPU, it needs about $need MiB (free some memory or set TTS_DEVICE=cpu)"
      return
    fi
  fi
  cd "$APP/src"
  # The compile caches of torch and triton (and their temporary files) go to the demo's own folder: their default,
  # /tmp/torchinductor_$USER, may belong to another demo on the same host. They hold compiled kernels, no visitor data.
  local C="$APP/cache"
  install -d -m 700 -o bluemagpie -g bluemagpie "$C" "$C/torchinductor" "$C/triton" "$C/tmp"
  # setpriv drops to the service user and keeps the environment; env -u keeps the install-time tokens out of it.
  # CUDA_DEVICE_ORDER makes cuda:N the same card as GPU N in nvidia-smi (used for the free-memory check above).
  HOME="$APP" TTS_CODE="$APP/src" TTS_TRUST_CF=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_DEVICE_ORDER=PCI_BUS_ID \
    TORCHINDUCTOR_CACHE_DIR="$C/torchinductor" TRITON_CACHE_DIR="$C/triton" TMPDIR="$C/tmp" USER=bluemagpie \
    AF_BUNDLE="$B" AF_TEXT_LM="$T" AF_FRONTEND_PYTHON="$APP/venv/bin/python" PKUSEG_HOME="$APP/pkuseg" \
    "${KEEP[@]}" demo env -u HF_TOKEN -u CF_TUNNEL_TOKEN \
    setpriv --reuid=bluemagpie --regid=bluemagpie --init-groups \
    "$APP/venv/bin/uvicorn" server:app --app-dir "$APP/src/deploy/demo" --host 127.0.0.1 --port 8002 \
    --ws-ping-interval 20 --no-server-header --no-access-log --no-proxy-headers --log-level warning
}

if [ "$WHAT" = all ] || [ "$WHAT" = demo ]; then
  start_demo
fi

if [ "$WHAT" = all ] || [ "$WHAT" = tunnel ]; then
  if [ -f /etc/cloudflared-tts/config.yml ]; then
    "${KEEP[@]}" tunnel cloudflared --no-autoupdate --config /etc/cloudflared-tts/config.yml tunnel run
  elif [ -n "${CF_TUNNEL_TOKEN:-}" ]; then
    TUNNEL_TOKEN="$CF_TUNNEL_TOKEN" "${KEEP[@]}" tunnel cloudflared --no-autoupdate tunnel run   # token via env, not argv
  else
    echo "no tunnel configured yet (run tunnel.sh)"
  fi
fi
