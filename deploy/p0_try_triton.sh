#!/usr/bin/env bash
set -uo pipefail
cd /home/RakSol/pi
echo "[before] triton:"; python3 -c "import triton;print(triton.__version__)" 2>&1 | tail -1
echo "[install] triton==3.4.0 from tsinghua ..."
python3 -m pip install --break-system-packages -q -i https://pypi.tuna.tsinghua.edu.cn/simple "triton==3.4.0" 2>&1 | tail -6
echo "[after] triton:"; python3 -c "import triton;print(triton.__version__)" 2>&1 | tail -1
echo "===== compile test ====="
python3 -u deploy/p0_compile_test.py 2>&1 | tail -25
echo "[try_triton] done"
