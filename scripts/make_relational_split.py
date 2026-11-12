"""构造关系/比较（relative size）任务的数据划分并落盘（CPU，几秒，零泄漏硬断言）。

支持两种 systematicity 模式（--mode）：
  · big_color（默认，V3 原行为）：BIG 槽颜色只能取 canonical、G2 用 heldout 整色。
      ⚠️ rel 首轮实测 p(big|color)=0 → G2=0 的结构性不可能。
  · big_hue_shape（V3b 软化）：所有 10 色都能当 BIG，但 BIG 槽 (hue,shape) 只取 canonical
      配对（每色 2 形状=20 对）；G2 的 BIG 槽用 counter 配对（从没以 BIG 出现）。SMALL 槽不受限。

产出（--prefix 决定文件名前缀、--out 决定 manifest 目录）：
  data/prepared/{prefix}_train_imgs.npy / {prefix}_train_labels.npy
  data/prepared/{prefix}_val_imgs.npy   / {prefix}_val_labels.npy
  data/prepared/{prefix}_test_seen_imgs.npy    / {prefix}_test_seen_labels.npy
  data/prepared/{prefix}_test_heldout_imgs.npy / {prefix}_test_heldout_labels.npy
  {out}/manifest.json

用法::

    # V3（原行为，默认；prefix=rel, out=runs/relational）
    & $py scripts\\make_relational_split.py

    # V3b（软化；prefix=rel2, out=runs/relational2）
    & $py scripts\\make_relational_split.py --mode big_hue_shape --prefix rel2 --out D:\\Pi\\runs\\relational2
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, r"D:\Pi")
from pi.data.relational import (  # noqa: E402
    DEFAULT_BIG_CANONICAL_COLORS, DEFAULT_BIG_HELDOUT_COLORS,
    REL_BIG_SIZE, REL_SMALL_SIZE, REL_FACTOR_NAMES, REL_FACTOR_SIZES,
    build_relational_split, big_slot_canonical_pairs, big_slot_counter_pairs,
)
from pi.data.shapes3d import HUE_NAMES, SHAPE_NAMES  # noqa: E402
from pi.data.multiobject import MO_GRAD_AMP  # noqa: E402

PREP = r"D:\Pi\data\prepared"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", type=str, default="big_color",
                    choices=["big_color", "big_hue_shape"],
                    help="systematicity 模式：big_color=V3 原行为；big_hue_shape=V3b 软化")
    ap.add_argument("--prefix", type=str, default="rel",
                    help="数据文件名前缀（rel / rel2 ...）")
    ap.add_argument("--n-train", type=int, default=1024)
    ap.add_argument("--n-val", type=int, default=256)
    ap.add_argument("--n-test-seen", type=int, default=40)
    ap.add_argument("--n-test-heldout", type=int, default=40)
    ap.add_argument("--big-canonical", nargs="+", type=int,
                    default=list(DEFAULT_BIG_CANONICAL_COLORS),
                    help="[仅 big_color 模式] BIG 槽在训练/验证/G1 允许的颜色下标集合")
    ap.add_argument("--big-heldout", nargs="+", type=int,
                    default=list(DEFAULT_BIG_HELDOUT_COLORS),
                    help="[仅 big_color 模式] BIG 槽在 G2 使用的留出颜色下标集合")
    ap.add_argument("--big-shapes-per-hue", type=int, default=2,
                    help="[仅 big_hue_shape 模式] 每个颜色当 BIG 时共现的形状数（默认 2 → 20 对）")
    ap.add_argument("--big-size", type=int, default=REL_BIG_SIZE)
    ap.add_argument("--small-size", type=int, default=REL_SMALL_SIZE)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--res", type=int, default=64)
    ap.add_argument("--prep", type=str, default=PREP)
    ap.add_argument("--out", type=str, default=r"D:\Pi\runs\relational")
    args = ap.parse_args()

    os.makedirs(args.prep, exist_ok=True)
    os.makedirs(args.out, exist_ok=True)

    print(f"mode = {args.mode}  prefix = {args.prefix}")
    if args.mode == "big_color":
        print(f"BIG canonical 颜色 = {args.big_canonical} "
              f"({[HUE_NAMES[c] for c in args.big_canonical]})")
        print(f"BIG heldout   颜色 = {args.big_heldout} "
              f"({[HUE_NAMES[c] for c in args.big_heldout]})")
    else:
        can = big_slot_canonical_pairs(args.big_shapes_per_hue)
        cnt = big_slot_counter_pairs(args.big_shapes_per_hue)
        print(f"BIG canonical 配对 = {len(can)}（每色 {args.big_shapes_per_hue} 形状）")
        print(f"  例: {[(HUE_NAMES[h], SHAPE_NAMES[s]) for h, s in can[:4]]} ...")
        print(f"BIG counter   配对 = {len(cnt)}（G2 的 BIG 槽用这些，从没以 BIG 出现）")
    print(f"尺寸档 BIG={args.big_size} SMALL={args.small_size}")

    split = build_relational_split(
        big_canonical_colors=args.big_canonical,
        big_heldout_colors=args.big_heldout,
        n_train=args.n_train, n_val=args.n_val,
        n_test_seen=args.n_test_seen, n_test_heldout=args.n_test_heldout,
        res=args.res, seed=args.seed,
        big_size=args.big_size, small_size=args.small_size,
        systematic=args.mode, big_shapes_per_hue=args.big_shapes_per_hue)

    p = args.prefix

    def save(name, arr):
        path = os.path.join(args.prep, name)
        np.save(path, arr)
        print(f"  saved {path}  shape={arr.shape}  dtype={arr.dtype}")

    print("\n保存：")
    for nm in ("train", "val", "test_seen", "test_heldout"):
        save(f"{p}_{nm}_imgs.npy", split[f"{nm}_imgs"])
        save(f"{p}_{nm}_labels.npy", split[f"{nm}_labels"])

    # ---- 二次硬断言（从内存数组再核） ----
    can_pairs = big_slot_canonical_pairs(args.big_shapes_per_hue)
    cnt_pairs = big_slot_counter_pairs(args.big_shapes_per_hue)
    can_set_p, cnt_set_p = set(can_pairs), set(cnt_pairs)
    can_cols = set(args.big_canonical)
    held_cols = set(args.big_heldout)

    def big_pair(r):
        return (int(r[0]), int(r[1])) if int(r[6]) == 0 else (int(r[2]), int(r[3]))

    def big_hue(r):
        return int(r[0]) if int(r[6]) == 0 else int(r[2])

    print("\n【零泄漏硬断言】")
    if args.mode == "big_color":
        for nm, allowed in (("train", can_cols), ("val", can_cols),
                            ("test_seen", can_cols), ("test_heldout", held_cols)):
            lb = split[f"{nm}_labels"]
            bad = sum(1 for r in lb if big_hue(r) not in allowed)
            assert bad == 0, f"[零泄漏失败] {nm}: {bad} 个 BIG 颜色越界"
            print(f"  {nm}: BIG 颜色全部 ∈ {sorted(allowed)} -> OK ({len(lb)} 场景)")
    else:
        for nm, allowed, tag in (("train", can_set_p, "canonical"), ("val", can_set_p, "canonical"),
                                 ("test_seen", can_set_p, "canonical"),
                                 ("test_heldout", cnt_set_p, "counter")):
            lb = split[f"{nm}_labels"]
            bad = sum(1 for r in lb if big_pair(r) not in allowed)
            assert bad == 0, f"[零泄漏失败] {nm}: {bad} 个 BIG (hue,shape) 越界"
            print(f"  {nm}: BIG (hue,shape) 全部 ∈ {tag} ({len(allowed)} 对) -> OK ({len(lb)} 场景)")

    # 自洽
    for nm in ("train", "val", "test_seen", "test_heldout"):
        lb = split[f"{nm}_labels"]
        for r in lb:
            lsz, rsz, bs = int(r[4]), int(r[5]), int(r[6])
            if bs == 0:
                assert lsz == args.big_size and rsz == args.small_size
            else:
                assert rsz == args.big_size and lsz == args.small_size
    print("  size 与 big_side 自洽（所有 split）-> OK")

    cov = split["coverage"]
    print("\n【覆盖计数（train）】")
    for k, v in cov.items():
        print(f"  {k}: {v}")
    if args.mode == "big_color":
        assert cov["big_only_canonical"]
        assert cov["big_hue_covered"] == len(can_cols)
        assert cov["small_hue_covered"] == 10
        assert cov["big_shape_covered"] == 4
        assert cov["small_shape_covered"] == 4
    else:
        assert cov["big_hue_covered"] == 10, "BIG 槽颜色未全覆盖（应 10 色都能当 BIG）"
        assert cov["big_shape_covered"] == 4
        assert cov["small_hue_covered"] == 10
        assert cov["small_shape_covered"] == 4
        assert cov["n_big_counter_in_train"] == 0
        assert cov["big_pairs_subset_canonical"]
        assert cov["n_big_canonical_covered"] == len(can_pairs)

    n_big_side = {
        "train": {"left": int((split["train_labels"][:, 6] == 0).sum()),
                  "right": int((split["train_labels"][:, 6] == 1).sum())},
        "test_heldout": {"left": int((split["test_heldout_labels"][:, 6] == 0).sum()),
                         "right": int((split["test_heldout_labels"][:, 6] == 1).sum())},
    }
    print("\n【big_side 平衡】", json.dumps(n_big_side, ensure_ascii=False))

    manifest = {
        "description": "关系/比较（relative size）任务：2 物体一大一小，big_side 随机；"
                       "文本为 'the bigger object on the {side} is a {c} {s} and the smaller ...'。",
        "systematic": args.mode,
        "systematic_desc": (
            "big_color: 训练 BIG 槽颜色只取 canonical，G2 用 heldout 整色（p(big|color)=0 风险）"
            if args.mode == "big_color" else
            "big_hue_shape: 所有 10 色都能当 BIG；训练 BIG 槽 (hue,shape) 只取 canonical 配对，"
            "G2 的 BIG 槽用 counter 配对（从没以 BIG 出现），SMALL 槽不受限"),
        "seed": int(args.seed), "res": int(args.res),
        "factor_names": list(REL_FACTOR_NAMES),
        "factor_sizes": [int(x) for x in REL_FACTOR_SIZES],
        "hue_names": list(HUE_NAMES), "shape_names": list(SHAPE_NAMES),
        "geometry": {"cy": 0.60, "left_cx": 0.28, "right_cx": 0.72,
                     "bg_grad_amp": float(MO_GRAD_AMP),
                     "big_size": int(args.big_size), "small_size": int(args.small_size),
                     "box_half_y": 24},
        "n_scenes_unique_train_space": int(split["n_scenes_unique_train_space"]),
        "sizes": {"train": int(len(split["train_labels"])),
                  "val": int(len(split["val_labels"])),
                  "test_seen": int(len(split["test_seen_labels"])),
                  "test_heldout": int(len(split["test_heldout_labels"]))},
        "big_side_balance": n_big_side,
        "coverage": cov,
        "files": {nm: f"{p}_{nm}" for nm in ("train", "val", "test_seen", "test_heldout")},
        "label_layout": "[left_hue, left_shape, right_hue, right_shape, "
                        "left_size, right_size, big_side]",
        "text_format": "the bigger object on the {left|right} is a {color_big} {shape_big} "
                       "and the smaller object on the {other side} is a {color_small} {shape_small}",
    }
    if args.mode == "big_color":
        manifest["big_canonical_colors"] = [int(c) for c in args.big_canonical]
        manifest["big_heldout_colors"] = [int(c) for c in args.big_heldout]
        manifest["big_canonical_color_names"] = [HUE_NAMES[c] for c in args.big_canonical]
        manifest["big_heldout_color_names"] = [HUE_NAMES[c] for c in args.big_heldout]
    else:
        manifest["big_canonical_colors"] = list(range(10))   # 所有色都能当 BIG
        manifest["big_heldout_colors"] = []
        manifest["big_shapes_per_hue"] = int(args.big_shapes_per_hue)
        manifest["n_big_canonical_pairs"] = len(can_pairs)
        manifest["n_big_counter_pairs"] = len(cnt_pairs)
        manifest["big_canonical_pairs"] = [
            {"hue": int(h), "shape": int(s), "color": HUE_NAMES[h], "shape_name": SHAPE_NAMES[s]}
            for h, s in can_pairs]
        manifest["big_counter_pairs"] = [
            {"hue": int(h), "shape": int(s), "color": HUE_NAMES[h], "shape_name": SHAPE_NAMES[s]}
            for h, s in cnt_pairs]

    mpath = os.path.join(args.out, "manifest.json")
    with open(mpath, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    print(f"\nmanifest -> {mpath}")
    print("\nALL RELATIONAL SPLIT CHECKS PASSED")


if __name__ == "__main__":
    main()
