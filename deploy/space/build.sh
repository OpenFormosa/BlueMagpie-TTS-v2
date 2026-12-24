#!/usr/bin/env bash
# Put everything the Hugging Face Space needs into one folder, ready to upload:
#   bash deploy/space/build.sh OUTDIR
# The engine's source is taken from the current commit (git archive), so commit first. No weights are copied: they are
# gated, and the Space downloads them itself with its HF_TOKEN secret.
set -euo pipefail
OUT="${1:?usage: build.sh OUTDIR}"
HERE="$(cd "$(dirname "$0")" && pwd)"; REPO="$(cd "$HERE/../.." && pwd)"
CLIENT=2.9.0          # @gradio/client, the browser client that belongs to the sdk_version in README.md
CLIENT_SHA256=e86d42735d752e13a33268039506e277bbb6a172e33fab6ae798db7205f93188
[ ! -e "$OUT" ] || [ -z "$(ls -A "$OUT")" ] || { echo "$OUT is not empty"; exit 1; }
mkdir -p "$OUT/engine"
git -C "$REPO" diff --quiet HEAD -- || { echo "uncommitted changes: commit them first"; exit 1; }
git -C "$REPO" archive HEAD decoder nan reading renderer-v2 renderer-v4 renderer-v5 renderer-v6 src scripts/install_assets.py LICENSE NOTICE.md | tar -x -C "$OUT/engine"
git -C "$REPO" rev-parse HEAD > "$OUT/engine/COMMIT"
cp "$HERE"/{README.md,app.py,space.js,requirements.txt} "$REPO"/deploy/demo/{synthesis.py,fake_engine.py} "$REPO/deploy/demo/web/index.html" "$OUT/"
curl -fsSL "https://registry.npmjs.org/@gradio/client/-/client-$CLIENT.tgz" | tar -xzO package/dist/index.min.js > "$OUT/gradio-client.js"
echo "$CLIENT_SHA256  $OUT/gradio-client.js" | sha256sum -c --quiet
echo "built $OUT from $(cat "$OUT/engine/COMMIT")"
