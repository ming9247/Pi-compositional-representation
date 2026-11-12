#!/usr/bin/env bash
set -uo pipefail
cd /home/RakSol/pi
NV="/usr/local/lib/python3.10/dist-packages/nvidia"
NVU="/home/RakSol/.local/lib/python3.10/site-packages/nvidia"
CS="/usr/local/lib/python3.10/dist-packages/cusparselt/lib"
LP="$CS"
for d in $(ls -d $NV/*/lib 2>/dev/null) $(ls -d $NVU/*/lib 2>/dev/null); do LP="$LP:$d"; done
export LD_LIBRARY_PATH="$LP:${LD_LIBRARY_PATH:-}"
echo "[fix4] import torch:"
python3 -c "import torch;print('torch',torch.__version__,'cuda',torch.version.cuda,'cudnn',torch.backends.cudnn.version(),'cuda_ok',torch.cuda.is_available())" 2>&1 | tail -4
echo "===== compile test ====="
python3 -u deploy/p0_compile_test.py 2>&1 | tail -20
echo "[fix4] done"
