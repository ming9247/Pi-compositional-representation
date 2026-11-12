#!/usr/bin/env bash
set -uo pipefail
echo "[try tsinghua pypi] nvidia-cusparselt-cu12"
python3 -m pip install --break-system-packages nvidia-cusparselt-cu12 -i https://pypi.tuna.tsinghua.edu.cn/simple 2>&1 | tail -8
echo "=== pip show ==="
python3 -m pip show nvidia-cusparselt-cu12 2>/dev/null | grep -E 'Name|Version|Location' || echo "not installed"
echo "=== find libcusparseLt ==="
find / -name 'libcusparseLt*' 2>/dev/null | head
