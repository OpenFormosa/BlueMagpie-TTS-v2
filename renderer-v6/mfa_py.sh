#!/bin/bash
# mfa_py.sh <script.py> [args]: run a python script of this directory in the text front-end environment (docs/installation.md).
# AF_FRONTEND_PYTHON = the python of that environment (default: python3 on PATH)
PY="${AF_FRONTEND_PYTHON:-$(command -v python3)}"
export PATH="$(dirname "$PY"):$PATH"      # the environment's binaries (mfa, OpenFst, Kaldi) next to its python
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd "$(dirname "$0")"
exec "$PY" -u "$@"
