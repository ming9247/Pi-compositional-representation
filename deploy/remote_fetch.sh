#!/usr/bin/env bash
# 把云端 runs/ 回传到本机（在云端执行，或用 scp）。示例用 rsync over ssh。
set -euo pipefail
ROOT="${ROOT:-/root/pi}"
LOCAL="${LOCAL:-D:/Pi/runs/cloud}"
mkdir -p "$LOCAL"
rsync -az --partial "$ROOT/runs/" "$LOCAL/"
echo "synced $ROOT/runs -> $LOCAL"
