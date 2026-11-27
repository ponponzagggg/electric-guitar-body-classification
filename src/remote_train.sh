#!/bin/bash
set -euo pipefail
BASE=/home/fyp-ik2604/aist4010_milestone_tmp
cd "$BASE"
export PIP_CACHE_DIR="$BASE/cache/pip"
export TMPDIR="$BASE/tmp"
export TORCH_HOME="$BASE/cache/torch"
export HF_HOME="$BASE/cache/hf"
export PYTHONUNBUFFERED=1
PY="$BASE/venv/bin/python"
"$PY" src/train.py --data data/processed/pilot --arch mobilenet_v3_small --outdir results/mobilenet_v3_small --batch-size 64 --num-workers 4
"$PY" src/train.py --data data/processed/pilot --arch scratch_cnn --outdir results/scratch_cnn --batch-size 64 --num-workers 4
