"""构造第 2 个组合任务（side×shape / hue×side systematicity）的数据划分并落盘。

CPU、几秒、零泄漏硬断言。复用 pi/data/multiobject.py 的渲染器（_render_many）与文本。

产出（--schema side_shape --prefix ss2 为例）
----
data/prepared/ss2_train_imgs.npy        / ss2_train_labels.npy
data/prepared/ss2_val_imgs.npy          / ss2_val_labels.npy
data/prepared/ss2_test_seen_imgs.npy    / ss2_test_seen_labels.npy
data/prepared/ss2_test_heldout_imgs.npy / ss2_test_heldout_labels.npy / ss2_test_heldout_which.npy
runs/task2/manifest_ss2.json
runs/task2/preview_ss2.png

用法::

    & $py scripts\\make_task2_split.py --schema side_shape --prefix ss2 --out runs/task2
    & $py scripts\\make_task2_split.py --schema hue_side   --prefix hs2 --out runs/task2
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, r"D:\Pi")
from pi.data.multiobject import (  # noqa: E402
    MO_FACTOR_NAMES,
    MO_FACTOR_SIZES,
    MO_GRAD_AMP,
    MO_ORIENT,
    MO_SCALE,
    render_text_mo,
)
from pi.data.multiobject_v3 import (  # noqa: E402
    HUE_SIDE_LEFT_CANONICAL_HUES,
    HUE_SIDE_RIGHT_CANONICAL_HUES,
    SIDE_SHAPE_LEFT_CANONICAL_SHAPES,
    SIDE_SHAPE_RIGHT_CANONICAL_SHAPES,
    _schema_config,
    build_split,
)
from pi.data.shapes3d import HUE_NAMES, SHAPE_NAMES  # noqa: E402

DEFAULT_PREFIX = {"side_shape": "ss2", "hue_side": "hs2"}


def _describe_schema(schema: str) -> dict:
    """给 manifest 用的 schema 描述（canonical / counter 集合，人类可读）。"""
    cfg = _schema_config(schema)
    if schema == "side_shape":
        return {
            "schema": "side_shape",
            "axis": "shape",
            "rule": "训练/val/test_seen: left_shape∈{0,1}, right_shape∈{2,3}（canonical 侧-形配对），hue 两侧自由",
            "canonical": {
                "left": {"shapes": [int(s) for s in SIDE_SHAPE_LEFT_CANONICAL_SHAPES],
                         "shape_names": [SHAPE_NAMES[s] for s in SIDE_SHAPE_LEFT_CANONICAL_SHAPES]},
                "right": {"shapes": [int(s) for s in SIDE_SHAPE_RIGHT_CANONICAL_SHAPES],
                          "shape_names": [SHAPE_NAMES[s] for s in SIDE_SHAPE_RIGHT_CANONICAL_SHAPES]},
            },
            "counter": {
                "left": {"shapes": [int(s) for s in cfg["left_cnt_vals"]],
                         "shape_names": [SHAPE_NAMES[s] for s in cfg["left_cnt_vals"]]},
                "right": {"shapes": [int(s) for s in cfg["right_cnt_vals"]],
                          "shape_names": [SHAPE_NAMES[s] for s in cfg["right_cnt_vals"]]},
            },
        }
    return {
        "schema": "hue_side",
        "axis": "hue",
        "rule": "训练/val/test_seen: left_hue∈{0..4}, right_hue∈{5..9}（canonical 侧-色配对），shape 两侧自由",
        "canonical": {
            "left": {"hues": [int(h) for h in HUE_SIDE_LEFT_CANONICAL_HUES],
                     "hue_names": [HUE_NAMES[h] for h in HUE_SIDE_LEFT_CANONICAL_HUES]},
            "right": {"hues": [int(h) for h in HUE_SIDE_RIGHT_CANONICAL_HUES],
                      "hue_names": [HUE_NAMES[h] for h in HUE_SIDE_RIGHT_CANONICAL_HUES]},
        },
        "counter": {
            "left": {"hues": [int(h) for h in cfg["left_cnt_vals"]],
                     "hue_names": [HUE_NAMES[h] for h in cfg["left_cnt_vals"]]},
            "right": {"hues": [int(h) for h in cfg["right_cnt_vals"]],
                      "hue_names": [HUE_NAMES[h] for h in cfg["right_cnt_vals"]]},
        },
    }


def _make_preview(split, schema, path, n_each=4):
    """每行：真值图 + 文本 + label。test_heldout 额外标注 counter 侧。"""
    from PIL import Image, ImageDraw

    which = split["test_heldout_which"]
    rows = []

    def add(tag, lab, img):
        txt = render_text_mo(np.asarray(lab, dtype=np.int64), 0.0, None)
        lbl = (f"{tag} L(h{int(lab[0])},s{int(lab[1])}) "
               f"R(h{int(lab[2])},s{int(lab[3])}) | {txt}")
        rows.append((lbl, np.asarray(img, dtype=np.uint8)))

    for i in range(min(n_each, len(split["train_labels"]))):
        add(f"train[{i}]", split["train_labels"][i], split["train_imgs"][i])
    for i in range(min(2, len(split["val_labels"]))):
        add(f"val[{i}]", split["val_labels"][i], split["val_imgs"][i])
    for i in range(min(2, len(split["test_seen_labels"]))):
        add(f"seen[{i}]", split["test_seen_labels"][i], split["test_seen_imgs"][i])
    for i in range(len(split["test_heldout_labels"])):
        tag = f"heldout[{i}] {'L-counter' if int(which[i]) == 0 else 'R-counter'}"
        add(tag, split["test_heldout_labels"][i], split["test_heldout_imgs"][i])

    cell, pad, text_w = 88, 6, 470
    W = cell + pad + text_w
    H = max(len(rows) * (cell + pad), 10)
    canvas = Image.new("RGB", (W, H), (255, 255, 255))
    dr = ImageDraw.Draw(canvas)
    for r, (lbl, im) in enumerate(rows):
        y = r * (cell + pad)
        canvas.paste(Image.fromarray(im).resize((cell, cell), Image.NEAREST), (0, y))
        dr.text((cell + pad + 2, y + cell // 2 - 5), lbl, fill=(0, 0, 0))
    canvas.save(path)
    return path, len(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--schema", choices=["side_shape", "hue_side"], default="side_shape")
    ap.add_argument("--prefix", type=str, default=None,
                    help="落盘前缀；缺省由 schema 决定（side_shape→ss2, hue_side→hs2）")
    ap.add_argument("--out", type=str, default=r"D:\Pi\runs\task2")
    ap.add_argument("--prep", type=str, default=r"D:\Pi\data\prepared")
    ap.add_argument("--n-train", type=int, default=600)
    ap.add_argument("--n-val", type=int, default=80)
    ap.add_argument("--n-test-seen", type=int, default=40)
    ap.add_argument("--n-test-heldout", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--res", type=int, default=64)
    args = ap.parse_args()

    prefix = args.prefix or DEFAULT_PREFIX[args.schema]
    os.makedirs(args.prep, exist_ok=True)
    os.makedirs(args.out, exist_ok=True)

    desc = _describe_schema(args.schema)
    print(f"schema = {args.schema}   prefix = {prefix}")
    print(f"  约束: {desc['rule']}")

    split = build_split(
        args.schema, n_train=args.n_train, n_val=args.n_val,
        n_test_seen=args.n_test_seen, n_test_heldout=args.n_test_heldout,
        res=args.res, seed=args.seed)

    def save(name, arr):
        p = os.path.join(args.prep, name)
        np.save(p, arr)
        print(f"  saved {os.path.basename(p)}  shape={arr.shape}  dtype={arr.dtype}")

    print("\n保存：")
    for nm in ("train", "val", "test_seen", "test_heldout"):
        save(f"{prefix}_{nm}_imgs.npy", split[f"{nm}_imgs"])
        save(f"{prefix}_{nm}_labels.npy", split[f"{nm}_labels"])
    save(f"{prefix}_test_heldout_which.npy", split["test_heldout_which"])

    # ---- 二次硬断言（从落盘数组再核） ----
    cfg = _schema_config(args.schema)
    left_can_set = set(cfg["left_can"])
    right_can_set = set(cfg["right_can"])

    def leak(labels, tag):
        bad = 0
        for r in labels:
            if (int(r[0]), int(r[1])) not in left_can_set:
                bad += 1
            if (int(r[2]), int(r[3])) not in right_can_set:
                bad += 1
        assert bad == 0, f"[零泄漏失败] {tag}: {bad}"
        return bad

    print("\n【零泄漏硬断言】")
    print(f"  train/val/test_seen 违反侧-{split['axis']} 约束的物体数 = "
          f"{leak(split['train_labels'], 'train')} / {leak(split['val_labels'], 'val')} / "
          f"{leak(split['test_seen_labels'], 'test_seen')}  -> OK")
    wh = split["test_heldout_which"]
    n_ok = 0
    for i, r in enumerate(split["test_heldout_labels"]):
        l_ok = (int(r[0]), int(r[1])) in left_can_set
        r_ok = (int(r[2]), int(r[3])) in right_can_set
        assert int(not l_ok) + int(not r_ok) == 1, f"test_heldout[{i}] 不是恰好 1 counter"
        assert (wh[i] == 0) == (not l_ok), f"test_heldout[{i}] which 不一致"
        n_ok += 1
    print(f"  test_heldout 每场景恰好 1 counter 且 which 一致（{n_ok} 场景）-> OK")

    cov = split["coverage"]
    print("\n【覆盖计数】")
    for k, v in cov.items():
        print(f"  {k}: {v}")
    assert cov[f"n_counter_{split['axis']}_in_train"] == 0, "train 出现了 counter 物体"
    assert cov[f"train_has_only_canonical_{split['axis']}"], "train 不是全 canonical"

    # 唯一场景数（train 可能重复）
    def uniq(labels):
        return len({(int(r[0]), int(r[1]), int(r[2]), int(r[3])) for r in labels})
    sizes = {nm: int(len(split[f"{nm}_labels"]))
             for nm in ("train", "val", "test_seen", "test_heldout")}
    uniq_counts = {nm: uniq(split[f"{nm}_labels"])
                   for nm in ("train", "val", "test_seen", "test_heldout")}
    print(f"\n  数量: {sizes}")
    print(f"  唯一场景数: {uniq_counts}  (完整 canonical×canonical 场景池 = {split['n_scenes_unique']})")

    # ---- 预览图 ----
    preview_path = os.path.join(args.out, f"preview_{prefix}.png")
    ppath, nrows = _make_preview(split, args.schema, preview_path)
    print(f"\npreview -> {ppath}  ({nrows} 行)")

    # ---- manifest ----
    manifest = {
        "description": f"第 2 个组合任务（{args.schema}）：{desc['rule']}；"
                       "test_heldout 恰好一个物体为反规范（counter）侧-属性配对。",
        "task": "task2",
        "schema": args.schema,
        "axis": desc["axis"],
        "prefix": prefix,
        "seed": int(args.seed), "res": int(args.res),
        "factor_names": list(MO_FACTOR_NAMES),
        "factor_sizes": [int(x) for x in MO_FACTOR_SIZES],
        "hue_names": list(HUE_NAMES), "shape_names": list(SHAPE_NAMES),
        "geometry": {"mo_scale": int(MO_SCALE), "mo_orient": int(MO_ORIENT),
                     "bg_grad_amp": float(MO_GRAD_AMP)},
        "canonical": desc["canonical"],
        "counter": desc["counter"],
        "n_scenes_unique": int(split["n_scenes_unique"]),
        "sizes": sizes,
        "unique_scenes": uniq_counts,
        "coverage": cov,
        "files": {nm: f"{prefix}_{nm}" for nm in ("train", "val", "test_seen", "test_heldout")},
        "which": {"0": "left object is counter", "1": "right object is counter"},
        "preview": os.path.basename(ppath),
    }
    mpath = os.path.join(args.out, f"manifest_{prefix}.json")
    with open(mpath, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    print(f"manifest -> {mpath}")
    print("\nALL TASK2 SPLIT CHECKS PASSED")


if __name__ == "__main__":
    main()
