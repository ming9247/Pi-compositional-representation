#!/usr/bin/env bash
# 设置 LD_LIBRARY_PATH 后运行 P0 基准矩阵
set -uo pipefail
cd /home/RakSol/pi
NV="/usr/local/lib/python3.10/dist-packages/nvidia"
NVU="/home/RakSol/.local/lib/python3.10/site-packages/nvidia"
CS="/usr/local/lib/python3.10/dist-packages/cusparselt/lib"
LP="$CS"
for d in $(ls -d $NV/*/lib 2>/dev/null) $(ls -d $NVU/*/lib 2>/dev/null); do LP="$LP:$d"; done
export LD_LIBRARY_PATH="$LP:${LD_LIBRARY_PATH:-}"
export PYTHONUNBUFFERED=1
echo "[matrix_env] torch: $(python3 -c 'import torch;print(torch.__version__)' 2>&1 | tail -1)"
bash deploy/p0_bench_matrix.sh /home/RakSol/pi
echo "[matrix_env] ALL DONE"
