#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

echo "============================================================================"
echo "  M33 v8 Ultra - SegVision Studio (Zero-Setup Cross-Platform Launcher)"
echo "============================================================================"

if [ ! -x ".venv/bin/python" ]; then
  PY_BIN=$(command -v python3.12 || command -v python3.11 || command -v python3.10 || command -v python3)
  echo "[SETUP] Creating .venv with ${PY_BIN}..."
  "${PY_BIN}" -m venv .venv
  .venv/bin/python -m pip install --upgrade pip

  if command -v nvidia-smi >/dev/null 2>&1; then
    echo "[SETUP] NVIDIA GPU detected -> Installing PyTorch CUDA 12.4..."
    .venv/bin/pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
  elif [[ "$(uname -s)" == "Darwin" ]]; then
    echo "[SETUP] macOS detected -> Installing PyTorch (Apple MPS / CPU)..."
    .venv/bin/pip install torch torchvision
  else
    echo "[SETUP] Installing PyTorch (CPU / default)..."
    .venv/bin/pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
  fi
  echo "[SETUP] Installing M33 requirements (transformers>=5.0.0)..."
  .venv/bin/pip install -r requirements.txt
fi

exec .venv/bin/python -X utf8 -B scripts/launch_demo.py "$@"
