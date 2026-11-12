#!/usr/bin/env bash
set -uo pipefail
cd /home/RakSol/pi
echo "[fix] install nvidia-cusparselt-cu12 (from pytorch cu128 index) ..."
python3 -m pip install --break-system-packages -q nvidia-cusparselt-cu12 \
  --index-url https://download.pytorch.org/whl/cu128 2>&1 | tail -4
# 组装 LD_LIBRARY_PATH：系统 + 用户 site 的所有 nvidia/*/lib
NV="/usr/local/lib/python3.10/dist-packages/nvidia"
NVU="/home/RakSol/.local/lib/python3.10/site-packages/nvidia"
LP=""
for d in $(ls -d $NV/*/lib 2>/dev/null) $(ls -d $NVU/*/lib 2>/dev/null); do LP="$LP:$d"; done
export LD_LIBRARY_PATH="$LP:${LD_LIBRARY_PATH:-}"
echo "[fix] LD_LIBRARY_PATH set (n=$(echo $LP | tr ':' '\n' | grep -c lib))"
echo "[fix] import torch:"
python3 -c "import torch;print('torch',torch.__version__,'cuda',torch.version.cuda,'cudnn',torch.backends.cudnn.version())" 2>&1 | tail -4
echo "===== compile test (with LD path) ====="
python3 -u deploy/p0_compile_test.py 2>&1 | tail -20
echo "[fix2] done"
