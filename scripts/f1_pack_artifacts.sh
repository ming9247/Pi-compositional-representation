#!/bin/bash
# F1 Phase C 云端产物回传（在新会话/新 WebSSH 链接下执行一次即可）
#
# 用法（实例 ~/pi 下）：
#   bash scripts/f1_pack_artifacts.sh            # 只打包结论级产物（约 60 MB）
#   bash scripts/f1_pack_artifacts.sh --with-ckpt # 额外打包 4 个 model_best.pt（约 1.3 GB）
#
# 产出：~/pi/f1_results.tgz  /  ~/pi/f1_ckpt.tgz
#
# 传输方案（本地 → 云端方向的 base64 注入已验证；云端 → 本端方向用 Wetty 文件协议）：
#   见 docs/52 §5 与 runs/f1_setgen/README_artifacts.md §5
set -eu
cd "$HOME/pi"

OUT=runs/f1_setgen
mkdir -p /tmp/f1fetch

echo "[1/3] 打包结论级产物 ..."
tar czf /tmp/f1fetch/f1_results.tgz \
  "$OUT/verdict.json" "$OUT/c1_curve.json" "$OUT/c2_r.json" \
  "$OUT"/c1/eval_*.json "$OUT/c1/queue.log" "$OUT"/c1/*/val_loss.csv \
  "$OUT/c2/blind" \
  "$OUT/c2/gen/setgen" "$OUT/c2/gen/dit" \
  "$OUT/logs/c2_sample.log" 2>/dev/null || true
# grid.png 体积大（各 20 MB），默认排除；需要时把 --exclude=grid.png 去掉
ls -lh /tmp/f1fetch/f1_results.tgz
md5sum /tmp/f1fetch/f1_results.tgz

if [ "${1:-}" = "--with-ckpt" ]; then
  echo "[2/3] 打包 checkpoints（约 1.3 GB）..."
  tar czf /tmp/f1fetch/f1_ckpt.tgz "$OUT"/c1/*/model_best.pt
  ls -lh /tmp/f1fetch/f1_ckpt.tgz
  md5sum /tmp/f1fetch/f1_ckpt.tgz
else
  echo "[2/3] 跳过 checkpoints（如需请加 --with-ckpt）"
fi

echo "[3/3] 切分为 8 MB 分片（便于 base64 注入回传）..."
mkdir -p /tmp/f1fetch/parts
rm -f /tmp/f1fetch/parts/*
for f in /tmp/f1fetch/*.tgz; do
  b=$(basename "$f" .tgz)
  split -b 8000000 -d "$f" "/tmp/f1fetch/parts/${b}.part"
done
ls -l /tmp/f1fetch/parts | head -30
echo
echo "完成。下一步：把 parts 逐个通过 Wetty 文件协议推给浏览器（见 README_artifacts.md §5），"
echo "或在实例内直接起一个临时 HTTP 服务，用本机 wget 拉取。"
