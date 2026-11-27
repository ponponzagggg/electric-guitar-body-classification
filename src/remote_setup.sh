#!/bin/bash
set -euo pipefail
BASE=/home/fyp-ik2604/aist4010_milestone_tmp
export PIP_CACHE_DIR="$BASE/cache/pip"
export TMPDIR="$BASE/tmp"
export TORCH_HOME="$BASE/cache/torch"
export HF_HOME="$BASE/cache/hf"
export PIP_DISABLE_PIP_VERSION_CHECK=1
mkdir -p "$PIP_CACHE_DIR" "$TMPDIR" "$TORCH_HOME" "$HF_HOME"
python3 -m venv "$BASE/venv"
"$BASE/venv/bin/pip" install --upgrade pip
"$BASE/venv/bin/pip" install torch torchvision pillow --index-url https://download.pytorch.org/whl/cu124
"$BASE/venv/bin/python" -c 'import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))'
