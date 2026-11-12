#!/usr/bin/env bash
# P0 基准矩阵：eager batch 扫描 + compile 对比，并采样 GPU 利用率。
# 用法： bash p0_bench_matrix.sh [ROOT]    (ROOT 默认 $HOME/pi，需含 pi/ 与 deploy/p0_bench.py)
set -uo pipefail
ROOT="${1:-$HOME/pi}"
PY="${PY:-python3}"
BENCH="$ROOT/deploy/p0_bench.py"
echo "[matrix] ROOT=$ROOT PY=$PY"

run() {
  local b="$1" c="$2" tag="b${1}_c${2}"
  nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits -lms 300 > "/tmp/util_$tag.log" 2>&1 &
  local up=$!
  "$PY" -u "$BENCH" --batch "$b" --compile "$c" --tag "$tag" 2>&1 | grep -E 'RESULT' | tail -2
  kill "$up" 2>/dev/null
  local avg
  avg=$(awk 'NF{v+=$1;n++}END{if(n)printf "%.0f",v/n}' "/tmp/util_$tag.log" 2>/dev/null)
  echo "UTIL tag=$tag avg_gpu_util=${avg}%"
}

echo "===== eager batch sweep ====="
for b in 32 64 128 256; do run "$b" 0; done

echo "===== torch.compile (batch 32,128) ====="
for b in 32 128; do run "$b" 1; done

echo "[matrix] done (compile 若打印 FAILED 即不可用)"
