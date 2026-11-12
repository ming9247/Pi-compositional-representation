#!/usr/bin/env bash
set -uo pipefail
cd /home/RakSol/pi
NV="/usr/local/lib/python3.10/dist-packages/nvidia"
NVU="/home/RakSol/.local/lib/python3.10/site-packages/nvidia"
CS="/usr/local/lib/python3.10/dist-packages/cusparselt/lib"
LP="$CS"; for d in $(ls -d $NV/*/lib 2>/dev/null) $(ls -d $NVU/*/lib 2>/dev/null); do LP="$LP:$d"; done
export LD_LIBRARY_PATH="$LP:${LD_LIBRARY_PATH:-}"
export PYTHONUNBUFFERED=1
echo "===== real trainer: EAGER (aux+EMA) ====="
python3 -u scripts/train_v2_fast.py --synthetic --arm pi --width 544 --depth 10 --batch 32 \
  --steps 250 --text_mode rand --aux con,gc --ema_every 10 --log_every 125 --out /tmp/rt_eager 2>&1 | grep -E '^step|RESULT' | tail -3
echo "===== real trainer: COMPILE (aux+EMA) ====="
python3 -u scripts/train_v2_fast.py --synthetic --arm pi --width 544 --depth 10 --batch 32 \
  --steps 250 --text_mode rand --aux con,gc --ema_every 10 --compile --log_every 125 --out /tmp/rt_compile 2>&1 | grep -E '^step|RESULT|Error|error' | tail -5
echo "[realtrain] done"
