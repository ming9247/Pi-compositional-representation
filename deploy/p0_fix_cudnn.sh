#!/usr/bin/env bash
set -uo pipefail
echo "=== find libcudnn ==="
find / -name 'libcudnn.so*' 2>/dev/null | head -20
echo "=== pip nvidia dirs ==="
ls /home/RakSol/.local/lib/python3.10/site-packages/nvidia/ 2>/dev/null
echo "--- system dist-packages nvidia ---"
ls /usr/local/lib/python3.10/dist-packages/nvidia/ 2>/dev/null
echo "=== try LD_LIBRARY_PATH from any found cudnn dir ==="
D=$(find / -name 'libcudnn.so.9' 2>/dev/null | head -1)
echo "found: $D"
if [ -n "$D" ]; then
  DD=$(dirname "$D")
  LD_LIBRARY_PATH="$DD:${LD_LIBRARY_PATH:-}" python3 -c "import torch;print('torch',torch.__version__,'cuda',torch.version.cuda,'cudnn',torch.backends.cudnn.version())" 2>&1 | tail -4
fi
