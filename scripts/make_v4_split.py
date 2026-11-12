"""构造 docs/29 C1/C2 第 2 任务的数据划分并落盘（CPU、几秒~1 分钟、零泄漏硬断言）。

产出（--task c1 --prefix c1 为例）
----
data/prepared/c1_train_imgs.npy / c1_train_labels.npy
data/prepared/c1_val_imgs.npy   / c1_val_labels.npy
data/prepared/c1_test_seen_imgs.npy    / c1_test_seen_labels.npy
data/prepared/c1_test_heldout_imgs.npy / c1_test_heldout_labels.npy / c1_test_heldout_which.npy
runs/task2v4/manifest_c1.json, preview_c1.png

用法::
    & $py scripts\\make_v4_split.py --task c1 --prefix c1
    & $py scripts\\make_v4_split.py --task c2 --prefix c2
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, r"D:\Pi")
from pi.data.multiobject_v4 import (  # noqa: E402
    TASKS, build_split, canonical_pairs, counter_pairs, render_text_task,
)
from pi.data.shapes3d import HUE_NAMES, SHAPE_NAMES  # noqa: E402

PREP = r"D:\Pi\data\prepared"
OUT = r"D:\Pi\runs\task2v4"


def _preview(task, split, path, n_each=6):
    from PIL import Image, ImageDraw
    rows = []

    def add(tag, lab, img):
        rows.append((f"{tag} {lab.tolist()} | {render_text_task(task, lab)}",
                     np.asarray(img, dtype=np.uint8)))

    for i in range(min(n_each, len(split["train_labels"]))):
        add(f"train[{i}]", split["train_labels"][i], split["train_imgs"][i])
    for i in range(min(3, len(split["test_seen_labels"]))):
        add(f"seen[{i}]", split["test_seen_labels"][i], split["test_seen_imgs"][i])
    for i in range(min(n_each, len(split["test_heldout_labels"]))):
        w = int(split["test_heldout_which"][i])
        add(f"HO[{i}] cnt={w}", split["test_heldout_labels"][i], split["test_heldout_imgs"][i])

    cell, pad, tw = 88, 6, 560
    canvas = Image.new("RGB", (cell + pad + tw, max(len(rows) * (cell + pad), 10)), (255, 255, 255))
    dr = ImageDraw.Draw(canvas)
    for r, (lbl, im) in enumerate(rows):
        y = r * (cell + pad)
        canvas.paste(Image.fromarray(im).resize((cell, cell), Image.NEAREST), (0, y))
        dr.text((cell + pad + 2, y + cell // 2 - 5), lbl, fill=(0, 0, 0))
    canvas.save(path)
    return path, len(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=list(TASKS), required=True)
    ap.add_argument("--prefix", type=str, default=None)
    ap.add_argument("--prep", type=str, default=PREP)
    ap.add_argument("--out", type=str, default=OUT)
    ap.add_argument("--n-train", type=int, default=600)
    ap.add_argument("--n-val", type=int, default=80)
    ap.add_argument("--n-test-seen", type=int, default=40)
    ap.add_argument("--n-test-heldout", type=int, default=40)
    ap.add_argument("--shapes-per-hue", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--res", type=int, default=64)
    args = ap.parse_args()

    prefix = args.prefix or args.task
    os.makedirs(args.prep, exist_ok=True)
    os.makedirs(args.out, exist_ok=True)

    can = canonical_pairs(args.shapes_per_hue)
    cnt = counter_pairs(args.shapes_per_hue)
    print(f"task={args.task} prefix={prefix}  n_objects={TASKS[args.task]['n_objects']}  "
          f"canonical={len(can)} counter={len(cnt)}")

    split = build_split(args.task, n_train=args.n_train, n_val=args.n_val,
                        n_test_seen=args.n_test_seen, n_test_heldout=args.n_test_heldout,
                        res=args.res, seed=args.seed, shapes_per_hue=args.shapes_per_hue)

    def save(name, arr):
        p = os.path.join(args.prep, name)
        np.save(p, arr)
        print(f"  saved {os.path.basename(p)} shape={arr.shape} dtype={arr.dtype}")

    for nm in ("train", "val", "test_seen", "test_heldout"):
        save(f"{prefix}_{nm}_imgs.npy", split[f"{nm}_imgs"])
        save(f"{prefix}_{nm}_labels.npy", split[f"{nm}_labels"])
    save(f"{prefix}_test_heldout_which.npy", split["test_heldout_which"])

    # 二次零泄漏断言（从落盘数组再核）
    n_obj = TASKS[args.task]["n_objects"]
    cnt_set = set(cnt)

    def leak(labels, tag):
        bad = 0
        for r in labels:
            for j in range(n_obj):
                if (int(r[2 * j]), int(r[2 * j + 1])) in cnt_set:
                    bad += 1
        assert bad == 0, f"[零泄漏失败] {tag}: {bad}"
        return bad

    print("\n【零泄漏硬断言】")
    print(f"  train/val/seen counter 物体数 = "
          f"{leak(split['train_labels'],'train')}/"
          f"{leak(split['val_labels'],'val')}/"
          f"{leak(split['test_seen_labels'],'seen')} -> OK")
    wh = split["test_heldout_which"]
    for i, r in enumerate(split["test_heldout_labels"]):
        cj = [j for j in range(n_obj) if (int(r[2 * j]), int(r[2 * j + 1])) in cnt_set]
        assert len(cj) == 1 and cj[0] == int(wh[i]), f"heldout[{i}] counter/which 不一致"
    print(f"  test_heldout 每场景恰好 1 counter 且 which 一致（{len(wh)} 场景）-> OK")

    prev_path, nrows = _preview(args.task, split, os.path.join(args.out, f"preview_{prefix}.png"))
    print(f"\npreview -> {prev_path} ({nrows} 行)")

    manifest = {
        "description": f"docs/29 {args.task}：{TASKS[args.task]['n_objects']} 物体 hue×shape "
                       f"systematicity（canonical 每色 {args.shapes_per_hue} 形；counter 仅 test_heldout）",
        "task": args.task, "prefix": prefix, "n_objects": n_obj,
        "seed": int(args.seed), "res": int(args.res),
        "shapes_per_hue": int(args.shapes_per_hue),
        "positions": TASKS[args.task]["positions"], "object_size": TASKS[args.task]["size"],
        "factor_names": [f"obj{i}_{k}" for i in range(n_obj) for k in ("hue", "shape")],
        "hue_names": list(HUE_NAMES), "shape_names": list(SHAPE_NAMES),
        "canonical_pairs": [{"hue": int(h), "shape": int(s)} for h, s in can],
        "counter_pairs": [{"hue": int(h), "shape": int(s)} for h, s in cnt],
        "n_canonical": len(can), "n_counter": len(cnt),
        "sizes": {nm: int(len(split[f"{nm}_labels"]))
                  for nm in ("train", "val", "test_seen", "test_heldout")},
        "coverage": split["coverage"],
        "files": {nm: f"{prefix}_{nm}" for nm in ("train", "val", "test_seen", "test_heldout")},
        "which": {"k": "k-th object slot is the counter object (0-based, left→right)"},
        "preview": os.path.basename(prev_path),
    }
    mpath = os.path.join(args.out, f"manifest_{prefix}.json")
    with open(mpath, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    print("manifest ->", mpath)
    print("ALL V4 SPLIT CHECKS PASSED")


if __name__ == "__main__":
    main()
