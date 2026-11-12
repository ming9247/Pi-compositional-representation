"""构造交互型任务 v2（色×形共现相关）的数据划分并落盘（CPU，几秒，零泄漏硬断言）。

产出
----
data/prepared/mo2_train_imgs.npy / mo2_train_labels.npy
data/prepared/mo2_val_imgs.npy   / mo2_val_labels.npy
data/prepared/mo2_test_seen_imgs.npy    / mo2_test_seen_labels.npy
data/prepared/mo2_test_heldout_imgs.npy / mo2_test_heldout_labels.npy / mo2_test_heldout_which.npy
runs/multiobject_v2/manifest.json

用法::

    & $py scripts\\make_multiobject_v2_split.py
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, r"D:\Pi")
from pi.data.multiobject_v2 import build_systematicity_split, canonical_pairs, counter_pairs  # noqa: E402
from pi.data.shapes3d import HUE_NAMES, SHAPE_NAMES  # noqa: E402
from pi.data.multiobject import MO_FACTOR_SIZES, MO_FACTOR_NAMES, MO_GRAD_AMP, MO_SCALE, MO_ORIENT  # noqa: E402

PREP = r"D:\Pi\data\prepared"
OUT = r"D:\Pi\runs\multiobject_v2"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-train", type=int, default=600)
    ap.add_argument("--n-val", type=int, default=80)
    ap.add_argument("--n-test-seen", type=int, default=40)
    ap.add_argument("--n-test-heldout", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--res", type=int, default=64)
    ap.add_argument("--shapes-per-hue", type=int, default=2,
                    help="每色共现的形状数：2=docs/17 原设定(canonical20/counter20)；3=更大canonical集(30/10)")
    ap.add_argument("--prefix", type=str, default="mo2",
                    help="落盘数据文件前缀（默认 mo2；更大canonical集用 mo2c3 以免覆盖）")
    ap.add_argument("--prep", type=str, default=PREP)
    ap.add_argument("--out", type=str, default=OUT)
    args = ap.parse_args()

    os.makedirs(args.prep, exist_ok=True)
    os.makedirs(args.out, exist_ok=True)

    can = canonical_pairs(args.shapes_per_hue)
    cnt = counter_pairs(args.shapes_per_hue)
    print(f"canonical 配对 = {len(can)}（每色与 {args.shapes_per_hue} 个形状共现）")
    for h, s in can:
        print(f"  {HUE_NAMES[h]:>7} × {SHAPE_NAMES[s]}")
    print(f"counter 配对（train/val/test_seen 一律不出现）= {len(cnt)}")
    for h, s in cnt:
        print(f"  {HUE_NAMES[h]:>7} × {SHAPE_NAMES[s]}")

    split = build_systematicity_split(
        n_train=args.n_train, n_val=args.n_val,
        n_test_seen=args.n_test_seen, n_test_heldout=args.n_test_heldout,
        res=args.res, seed=args.seed, shapes_per_hue=args.shapes_per_hue)

    def save(name, arr):
        p = os.path.join(args.prep, name)
        np.save(p, arr)
        print(f"  saved {p}  shape={arr.shape}  dtype={arr.dtype}")

    print("\n保存：")
    for nm in ("train", "val", "test_seen", "test_heldout"):
        save(f"{args.prefix}_{nm}_imgs.npy", split[f"{nm}_imgs"])
        save(f"{args.prefix}_{nm}_labels.npy", split[f"{nm}_labels"])
    save(f"{args.prefix}_test_heldout_which.npy", split["test_heldout_which"])

    # ---- 二次硬断言（从落盘数组再核） ----
    cnt_set = set(cnt)
    can_set = set(can)

    def leak(labels, tag):
        bad = 0
        for r in labels:
            if (int(r[0]), int(r[1])) in cnt_set:
                bad += 1
            if (int(r[2]), int(r[3])) in cnt_set:
                bad += 1
        assert bad == 0, f"[零泄漏失败] {tag}: {bad}"
        return bad

    print("\n【零泄漏硬断言】")
    print(f"  train/val/test_seen 含 counter 物体数 = "
          f"{leak(split['train_labels'],'train')} / {leak(split['val_labels'],'val')} / "
          f"{leak(split['test_seen_labels'],'test_seen')}  -> OK")
    wh = split["test_heldout_which"]
    n_ok = 0
    for i, r in enumerate(split["test_heldout_labels"]):
        cl = (int(r[0]), int(r[1])) in cnt_set
        cr = (int(r[2]), int(r[3])) in cnt_set
        assert int(cl) + int(cr) == 1 and (wh[i] == 0) == cl
        n_ok += 1
    print(f"  test_heldout 每场景恰好 1 counter 且 which 一致（{n_ok} 场景）-> OK")

    cov = split["coverage"]
    print("\n【覆盖计数】")
    for k, v in cov.items():
        print(f"  {k}: {v}")
    assert cov["n_counter_in_train"] == 0, "train 出现了 counter 配对"
    assert cov["train_has_only_canonical"], "train 不是全 canonical"

    manifest = {
        "description": f"交互型 systematicity 任务：色×形共现相关。canonical=每色与 {args.shapes_per_hue} 个形状共现；"
                       "counter 在 train/val/test_seen 一律不出现，仅在 test_heldout 出现。",
        "seed": int(args.seed), "res": int(args.res),
        "shapes_per_hue": int(args.shapes_per_hue),
        "prefix": str(args.prefix),
        "factor_names": list(MO_FACTOR_NAMES),
        "factor_sizes": [int(x) for x in MO_FACTOR_SIZES],
        "hue_names": list(HUE_NAMES), "shape_names": list(SHAPE_NAMES),
        "geometry": {"mo_scale": int(MO_SCALE), "mo_orient": int(MO_ORIENT),
                     "bg_grad_amp": float(MO_GRAD_AMP)},
        "canonical_pairs": [{"hue": int(h), "shape": int(s), "color": HUE_NAMES[h],
                             "shape_name": SHAPE_NAMES[s]} for h, s in can],
        "counter_pairs": [{"hue": int(h), "shape": int(s), "color": HUE_NAMES[h],
                           "shape_name": SHAPE_NAMES[s]} for h, s in cnt],
        "n_canonical": len(can), "n_counter": len(cnt),
        "n_scenes_unique": int(split["n_scenes_unique"]),
        "sizes": {"train": int(len(split["train_labels"])), "val": int(len(split["val_labels"])),
                  "test_seen": int(len(split["test_seen_labels"])),
                  "test_heldout": int(len(split["test_heldout_labels"]))},
        "coverage": cov,
        "files": {nm: f"{args.prefix}_{nm}" for nm in ("train", "val", "test_seen", "test_heldout")},
    }
    mpath = os.path.join(args.out, "manifest.json")
    with open(mpath, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    print(f"\nmanifest -> {mpath}")
    print("\nALL V2 SPLIT CHECKS PASSED")


if __name__ == "__main__":
    main()
