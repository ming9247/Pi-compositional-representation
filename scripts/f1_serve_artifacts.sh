#!/bin/bash
# 在云端实例内起一个临时只读 HTTP 服务，便于本机直接 wget 拉取产物
# 用法：bash scripts/f1_serve_artifacts.sh [port] [dir]
set -eu
PORT="${1:-18080}"
DIR="${2:-/tmp/f1fetch}"
cd "$DIR"
echo "serving $DIR on 0.0.0.0:$PORT"
exec python3 -m http.server "$PORT" --bind 0.0.0.0