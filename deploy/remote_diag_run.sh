#!/usr/bin/env bash
set -uo pipefail
cd /home/RakSol/pi
export HF_HUB_DISABLE_XET=1
export HF_ENDPOINT="https://hf-mirror.com"
export HF_HOME="/home/RakSol/pi/.cache/hf"
export PYTHONUNBUFFERED=1
python3 -u deploy/remote_diag_sample.py
echo "[diag] done rc=$?"
