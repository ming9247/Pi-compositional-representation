"""构造多物体绑定任务的数据划分并落盘（CPU，几秒，零泄漏硬断言）。

产出
----
data/prepared/mo_train_imgs.npy / mo_train_labels.npy
data/prepared/mo_val_imgs.npy   / mo_val_labels.npy
data/prepared/mo_test_seen_imgs.npy    / mo_test_seen_labels.npy     （G1 已见组合）
data/prepared/mo_test_heldout_imgs.npy / mo_test_heldout_labels.npy  （G2 留出组合）
runs/multiobject/manifest.json

零泄漏口径：**任意物体（左或右）都不得出现任何留出的 (hue,shape) 组合**；
train/val/test_seen 都不含留出组合（硬断言），只有 test_heldout 故意含。

用法::

    & $py scripts\\make_multiobject_split.py
    # 可选：--n-train 1024 --n-val 256 --seed 0
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, r"D:\Pi")
from pi.data.multiobject import (  # noqa: E402
    BOX_HALF_Y, MO_FACTOR_NAMES, MO_FACTOR_SIZES, MO_GRAD_AMP, MO_HUE_N,
    MO_ORIENT, MO_SCALE, MO_SHAPE_N, build_multiobject_split, default_heldout_pairs,
)
from pi.data.shapes3d import HUE_NAMES, SHAPE_NAMES  # noqa: E402

PREP = r"D:\Pi\data\prepared"
OUT = r"D:\Pi\runs\multiobject"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-train", type=int, default=1024)
    ap.add_argument("--n-val", type=int, default=256)
    ap.add_argument("--n-test-seen", type=int, default=40)
    ap.add_argument("--n-test-heldout", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--res", type=int, default=64)
    ap.add_argument("--prep", type=str, default=PREP)
    ap.add_argument("--out", type=str, default=OUT)
    args = ap.parse_args()

    os.makedirs(args.prep, exist_ok=True)
    os.makedirs(args.out, exist_ok=True)

    heldout_pairs = default_heldout_pairs()
    print("留出 (hue,shape) 组合（任意物体都不得出现）：")
    for h, s in heldout_pairs:
        print(f"  ({h},{s}) = {HUE_NAMES[h]} × {SHAPE_NAMES[s]}")

    split = build_multiobject_split(
        heldout_pairs=heldout_pairs,
        n_train=args.n_train, n_val=args.n_val,
        n_test_seen=args.n_test_seen, n_test_heldout=args.n_test_heldout,
        res=args.res, seed=args.seed,
    )

    # ---------- 保存 npy ----------
    def save(name, arr):
        p = os.path.join(args.prep, name)
        np.save(p, arr)
        print(f"  saved {p}  shape={arr.shape}  dtype={arr.dtype}")

    print("\n保存：")
    save("mo_train_imgs.npy", split["train_imgs"])
    save("mo_train_labels.npy", split["train_labels"])
    save("mo_val_imgs.npy", split["val_imgs"])
    save("mo_val_labels.npy", split["val_labels"])
    save("mo_test_seen_imgs.npy", split["test_seen_imgs"])
    save("mo_test_seen_labels.npy", split["test_seen_labels"])
    save("mo_test_heldout_imgs.npy", split["test_heldout_imgs"])
    save("mo_test_heldout_labels.npy", split["test_heldout_labels"])

    # ---------- 零泄漏 + 覆盖 二次硬断言（从落盘数组再核一遍） ----------
    ho = set(heldout_pairs)

    def check_clean(labels, tag):
        n_bad = 0
        for row in labels:
            if (int(row[0]), int(row[1])) in ho:
                n_bad += 1
            if (int(row[2]), int(row[3])) in ho:
                n_bad += 1
        assert n_bad == 0, f"[零泄漏失败] {tag}: {n_bad} 个物体用了留出组合"
        return n_bad

    print("\n【零泄漏硬断言】")
    n_tr = check_clean(split["train_labels"], "train")
    n_va = check_clean(split["val_labels"], "val")
    n_ts = check_clean(split["test_seen_labels"], "test_seen")
    print(f"  train / val / test_seen 含留出组合的物体数 = {n_tr} / {n_va} / {n_ts}  -> OK")

    # test_heldout 必须恰好每个场景一个留出物体
    n_ho_objs = 0
    for row in split["test_heldout_labels"]:
        c = int((int(row[0]), int(row[1])) in ho) + int((int(row[2]), int(row[3])) in ho)
        assert c == 1, f"test_heldout 场景不是恰好 1 个留出物体：{row}"
        n_ho_objs += c
    print(f"  test_heldout 每个场景恰好 1 个留出物体（共 {n_ho_objs} 个）-> OK")

    # 覆盖：train 里每个 hue / shape 都出现
    for col, n, nm in ((0, MO_HUE_N, "left_hue"), (1, MO_SHAPE_N, "left_shape"),
                       (2, MO_HUE_N, "right_hue"), (3, MO_SHAPE_N, "right_shape")):
        cnt = np.bincount(split["train_labels"][:, col], minlength=n)
        assert int((cnt > 0).sum()) == n, f"{nm} 覆盖不足：{cnt.tolist()}"
    print("  train 左/右 hue 10/10、shape 4/4 全覆盖 -> OK")

    # ---------- manifest ----------
    manifest = {
        "description": "多物体属性绑定任务（2 物体，各带 hue×shape）。留出若干 (hue,shape) 组合，"
                       "任意物体都不出现留出组合。train/val/test_seen 零泄漏。",
        "seed": int(args.seed),
        "res": int(args.res),
        "factor_names": list(MO_FACTOR_NAMES),
        "factor_sizes": [int(x) for x in MO_FACTOR_SIZES],
        "geometry": {
            "mo_scale": int(MO_SCALE), "mo_orient": int(MO_ORIENT),
            "bg_grad_amp": float(MO_GRAD_AMP),
            "box_half_y": int(BOX_HALF_Y),
            "note": "scale/orientation 为固定单值；scale 已从初版 4 放大到 7 "
                    "(约覆盖 20-23% 面积)，背景加共享垂直灰渐变，用于避免 tokenizer 坍塌到均值。",
        },
        "hue_names": list(HUE_NAMES),
        "shape_names": list(SHAPE_NAMES),
        "heldout_pairs": [{"hue": int(h), "shape": int(s),
                           "color": HUE_NAMES[h], "shape_name": SHAPE_NAMES[s]}
                          for h, s in heldout_pairs],
        "allowed_combos": [list(c) for c in split["allowed_combos"]],
        "n_scenes_unique": int(split["n_scenes_unique"]),
        "sizes": {
            "train": int(len(split["train_labels"])),
            "val": int(len(split["val_labels"])),
            "test_seen": int(len(split["test_seen_labels"])),
            "test_heldout": int(len(split["test_heldout_labels"])),
        },
        "factor_counts": split["factor_counts"],
        "coverage": split["coverage"],
        "zero_leak": True,
        "files": {
            "train_imgs": "mo_train_imgs.npy", "train_labels": "mo_train_labels.npy",
            "val_imgs": "mo_val_imgs.npy", "val_labels": "mo_val_labels.npy",
            "test_seen_imgs": "mo_test_seen_imgs.npy", "test_seen_labels": "mo_test_seen_labels.npy",
            "test_heldout_imgs": "mo_test_heldout_imgs.npy",
            "test_heldout_labels": "mo_test_heldout_labels.npy",
        },
    }
    mpath = os.path.join(args.out, "manifest.json")
    with open(mpath, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    print(f"\nmanifest -> {mpath}")

    # 打印因子计数
    print("\n【各因子取值计数】")
    for tag, rep in split["factor_counts"].items():
        print(f"  [{tag}]")
        for k, v in rep.items():
            print(f"    {k}: {v}")
    print("\nALL SPLIT CHECKS PASSED")


if __name__ == "__main__":
    main()
