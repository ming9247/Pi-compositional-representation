#!/bin/bash
# F1 C1 队列：2 seeds × 2 arms，严格同 init/data seed；setgen 从 dit 共享初始化。
# 在 ~/pi 下运行： bash deploy/f1_c1_queue.sh
set -u
cd "$HOME/pi" || exit 1
source deploy/runenv.sh 2>/dev/null || true
export PYTHONUNBUFFERED=1

mkdir -p runs/f1_setgen/c1
Q=runs/f1_setgen/c1/queue.log
: > "$Q"
for seed in 0 1; do
  data_seed=$((20240101 + seed))
  for arm in dit setgen; do
    out="runs/f1_setgen/c1/${arm}_s${seed}"
    shared=""
    if [ "$arm" = "setgen" ]; then shared="dit"; fi
    echo "[queue] $(date -Is) start arm=$arm seed=$seed data_seed=$data_seed" | tee -a "$Q"
    bash deploy/f1_run_arm.sh "$arm" 20000 "$out" "$seed" "$data_seed" "$shared"
    rc=$?
    echo "[queue] $(date -Is) done arm=$arm seed=$seed rc=$rc" | tee -a "$Q"
    if [ -f "$out/model_best.pt" ]; then
      echo "[queue] $(date -Is) eval $arm seed=$seed" | tee -a "$Q"
      python3 scripts/eval_val_flow.py \
        --ckpt "$out/model_best.pt" --arm "$arm" \
        --data runs/real/qwen15k/latents.npy \
        --manifest runs/real/qwen15k/manifest.json \
        --split_json runs/real/qwen15k/split_v2.json \
        --val_offset 256 --val_limit 512 --val_batch 32 --val_seed 20240101 \
        --n_boot 1000 \
        --out "runs/f1_setgen/c1/eval_${arm}_s${seed}.json" >> "$out/train.log" 2>&1
      echo "[queue] $(date -Is) eval done arm=$arm seed=$seed rc=$?" | tee -a "$Q"
    else
      echo "[queue] WARNING missing model_best.pt for $arm seed=$seed" | tee -a "$Q"
    fi
  done
done
echo "[queue] ALL DONE $(date -Is)" | tee -a "$Q"
