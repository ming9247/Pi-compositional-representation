"""为真实国风数据生成固定 train/val 划分（A 轮泛化导向评测，见 docs/38 §2）。

产出 runs/real/guofeng2430/split.json：
    {"seed":0, "n_total":2430, "n_train":2200, "n_val":230,
     "train":[...全局索引...], "val":[...]}

约定：latents.npy / text_emb.npz / caps_v2.json 三者按行索引一致；
本脚本只切索引，三者在训练/采样端用同一索引切片即可对齐。

用法：
    python scripts/prepare_split.py                 # 默认 2200/230, seed 0
    python scripts/prepare_split.py --n_val 200 --seed 1
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "runs", "real", "guofeng2430")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default=DATA_DIR)
    ap.add_argument("--n_val", type=int, default=230)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    man = json.load(open(os.path.join(args.data_dir, "manifest.json"), encoding="utf-8"))
    n_total = int(man.get("n") or len(man.get("paths", [])))
    if n_total <= 0:
        raise SystemExit("manifest.n 缺失或为 0")

    rng = np.random.RandomState(args.seed)
    perm = rng.permutation(n_total)
    n_val = min(int(args.n_val), n_total - 1)
    val = np.sort(perm[:n_val]).tolist()
    train = np.sort(perm[n_val:]).tolist()

    out = args.out or os.path.join(args.data_dir, "split.json")
    payload = {
        "seed": int(args.seed),
        "n_total": n_total,
        "n_train": len(train),
        "n_val": len(val),
        "train": train,
        "val": val,
    }
    with open(out, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False)
    print(f"[prepare_split] n_total={n_total} train={len(train)} val={len(val)} seed={args.seed} -> {out}")
    # 健全性检查：训练/验证互斥且并集完整
    assert not (set(train) & set(val)), "train/val 有交集"
    assert len(set(train) | set(val)) == n_total, "划分未覆盖全部样本"


if __name__ == "__main__":
    main()
