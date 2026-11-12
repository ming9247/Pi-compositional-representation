#!/usr/bin/env bash
# 检查云端依赖与 GPU 就绪
set +e
echo "=== torch ==="
python3 - <<'PY'
import torch
print("torch", torch.__version__, "cuda", torch.cuda.is_available(),
      torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
print("cudnn", torch.backends.cudnn.version())
PY
echo "=== deps ==="
for m in diffusers transformers safetensors accelerate huggingface_hub PIL numpy; do
  python3 - "$m" <<'PY'
import importlib, sys
m = sys.argv[1]
try:
    mod = importlib.import_module(m)
    print(m, getattr(mod, "__version__", "ok"))
except Exception as e:
    print(m, "MISSING", type(e).__name__, str(e)[:120])
PY
done
echo "=== procs ==="
pgrep -af 'pip|remote_setup' | grep -v pgrep | head
