#!/usr/bin/env bash
set -uo pipefail
cd /home/RakSol/pi
echo "[torch] before:"; python3 -c "import torch,triton;print(torch.__version__, triton.__version__)" 2>&1 | tail -2
echo "[install] torch==2.7.1+cu128 from download.pytorch.org ..."
python3 -m pip install --break-system-packages -U "torch==2.7.1+cu128" \
  --index-url https://download.pytorch.org/whl/cu128 \
  --extra-index-url https://pypi.tuna.tsinghua.edu.cn/simple 2>&1 | tail -18
echo "[torch] after:"; python3 -c "import torch,triton;print('torch',torch.__version__,'cuda',torch.version.cuda,'triton',triton.__version__)" 2>&1 | tail -3
echo "===== compile test ====="
python3 -u deploy/p0_compile_test.py 2>&1 | tail -25
echo "[upgrade] done"
