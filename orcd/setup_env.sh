#!/bin/bash
# One-time, on the ORCD login node:  bash orcd/setup_env.sh
# Creates a venv with CUDA torch, nnU-Net v2 and this repo (editable).
set -euo pipefail
source "$(dirname "$0")/env.sh"
module load miniforge/25.11.0-0
[ -x "$VENV/bin/python" ] || python -m venv "$VENV"
"$VENV/bin/python" -m pip install -q --upgrade pip
# CUDA 12.6 build: runs on any driver >= 560 (the default PyPI wheel is CUDA 13.2 and needs the newest drivers)
"$VENV/bin/python" -m pip install -q --force-reinstall "torch==2.14.1" --index-url https://download.pytorch.org/whl/cu126
"$VENV/bin/python" -m pip install -q "nnunetv2==2.8.1"
"$VENV/bin/python" -m pip install -q -e "$REPO_DIR"
"$VENV/bin/python" -c "import torch, nnunetv2, brainseg; print('torch', torch.__version__, 'cuda build', torch.version.cuda)"
