#!/usr/bin/env bash
# 安装云端依赖（容器内可直接 break-system-packages），输出到日志便于监控
set -uo pipefail
echo "[pip] start $(date -u +%FT%TZ)"
python3 -m pip install --break-system-packages --no-input --upgrade \
  diffusers transformers safetensors accelerate huggingface_hub
rc=$?
echo "[pip] rc=$rc"
if [ $rc -ne 0 ]; then
  echo "[pip] retry with --user"
  python3 -m pip install --user --no-input --upgrade \
    diffusers transformers safetensors accelerate huggingface_hub
  rc=$?
  echo "[pip2] rc=$rc"
fi
echo "[pip] versions:"
python3 - <<'PY'
import importlib
for m in ("diffusers","transformers","safetensors","accelerate","huggingface_hub"):
    try:
        mod=importlib.import_module(m); print(" ",m,getattr(mod,"__version__","?"))
    except Exception as e:
        print(" ",m,"MISSING",str(e)[:100])
PY
echo "[pip] DONE $(date -u +%FT%TZ)"
