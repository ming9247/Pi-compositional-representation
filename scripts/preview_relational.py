"""关系/比较（relative size）任务的数据预览 + 完整性校验 + SizeAwareJudge 校准（CPU，几秒）。

产出 runs/relational/preview.png
  · 行1：big 在左 / 在右 对照（同一组属性，关系翻转）
  · 行2：固定属性、只改 BIG 物体颜色（展示尺寸+颜色都清楚）
  · 行3：同一 (hue,shape) 分别在 size=SMALL / size=BIG 下渲染（肉眼确认大小可辨）
  · 行4：G2 样例（BIG 槽用 heldout 颜色 7/8/9）

并校验：
  · 文本唯一（不同场景 → 不同文本）、无 <unk>
  · BIG/SMALL 尺寸在像素上清晰可辨（judge 判 size）
  · SizeAwareJudge 在真值图上 both≈1.0（hue/shape/size 全对）

用法::

    & $py scripts\\preview_relational.py
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, r"D:\Pi")
from pi.data.relational import (  # noqa: E402
    DEFAULT_BIG_CANONICAL_COLORS, DEFAULT_BIG_HELDOUT_COLORS,
    REL_BIG_SIZE, REL_SMALL_SIZE,
    SizeAwareJudge, build_rel_vocab, build_relational_split,
    big_slot_canonical_pairs, big_slot_counter_pairs,
    calibrate_judge_rel, render_scene_rel, render_text_rel, _rel_to_label,
)
from pi.data.shapes3d import HUE_NAMES, SHAPE_NAMES  # noqa: E402

OUT = r"D:\Pi\runs\relational\preview.png"
CELL = 96
LABEL_H = 30
PAD = 4


def _render_grid(rows, path):
    ncol = max(len(imgs) for _, imgs in rows)
    W = ncol * (CELL + PAD) - PAD
    H = len(rows) * (CELL + LABEL_H + PAD) - PAD
    canvas = Image.new("RGB", (max(W, 10), max(H, 10)), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    for r, (label, imgs) in enumerate(rows):
        y = r * (CELL + LABEL_H + PAD)
        draw.text((2, y), label, fill=(0, 0, 0))
        for c, im in enumerate(imgs):
            x = c * (CELL + PAD)
            arr = (np.clip(np.asarray(im, dtype=np.float32), 0, 1) * 255).astype(np.uint8)
            pil = Image.fromarray(arr).resize((CELL, CELL), Image.NEAREST)
            canvas.paste(pil, (x, y + LABEL_H))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    canvas.save(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", type=str, default="big_color",
                    choices=["big_color", "big_hue_shape"],
                    help="systematicity 模式：big_color=V3 原行为；big_hue_shape=V3b 软化(rel2)")
    ap.add_argument("--big-shapes-per-hue", type=int, default=2)
    ap.add_argument("--out", type=str, default=OUT)
    args = ap.parse_args()

    rng = np.random.default_rng(0)
    vocab = build_rel_vocab()
    print(f"mode = {args.mode}  vocab size = {len(vocab)}  itos = {vocab.itos}")

    # ---------------- 文本完整性校验 ----------------
    n_unk = 0
    texts_all = set()
    for bs in (0, 1):
        for bh in range(10):
            for bsh in range(4):
                for sh in range(10):
                    for ssh in range(4):
                        lab = _rel_to_label(bs, bh, bsh, sh, ssh,
                                            REL_BIG_SIZE, REL_SMALL_SIZE)
                        t = render_text_rel(lab, 0.0, None)
                        ids, _ = vocab.encode(t, max_len=24)
                        if 1 in ids:
                            n_unk += 1
                        texts_all.add(t)
    assert n_unk == 0, f"文本含 <unk>：{n_unk} 条"
    # 场景 → 文本应唯一（同 BS 下 10*4*10*4=1600 属性组合 × 2 侧）
    n_expect = 2 * 10 * 4 * 10 * 4
    assert len(texts_all) == n_expect, f"文本唯一性失败：{len(texts_all)} vs {n_expect}"
    print(f"[OK] {n_expect} 个场景 → {len(texts_all)} 种唯一文本，无 <unk>")

    # omit 抽查不含 <unk>
    rng2 = np.random.default_rng(7)
    for _ in range(200):
        bs = int(rng2.integers(0, 2)); bh = int(rng2.integers(0, 10))
        bsh = int(rng2.integers(0, 4)); sh = int(rng2.integers(0, 10))
        ssh = int(rng2.integers(0, 4))
        lab = _rel_to_label(bs, bh, bsh, sh, ssh, REL_BIG_SIZE, REL_SMALL_SIZE)
        t = render_text_rel(lab, 0.4, rng2)
        ids, _ = vocab.encode(t, max_len=24)
        assert 1 not in ids, f"omit 文本含 <unk>：{t}"
    print("[OK] omit_prob=0.4 随机 200 条文本无 <unk>")

    # ---------------- 预览图 ----------------
    rows = []

    # 行1：同一组属性，big 在左 vs 在右（关系翻转）
    imgs = []
    combos = [((0, 0, REL_BIG_SIZE), (6, 2, REL_SMALL_SIZE)),   # 左红立方BIG / 右蓝球SMALL
              ((2, 3, REL_BIG_SIZE), (4, 1, REL_SMALL_SIZE)),   # 左黄胶囊BIG / 右薄荷柱SMALL
              ((3, 2, REL_BIG_SIZE), (9, 0, REL_SMALL_SIZE)),   # 左绿球BIG / 右粉立方SMALL
              ((5, 1, REL_BIG_SIZE), (1, 3, REL_SMALL_SIZE))]   # 左青柱BIG / 右橙胶囊SMALL
    for (lb, sb) in combos:
        imgs.append(render_scene_rel_raw_wrap(lb, sb, big_on_left=True, seed=1))
    rows.append(("row1: SAME attributes, big on LEFT (red cube BIG / blue sphere small, ...)", imgs))
    imgs = [render_scene_rel_raw_wrap(lb, sb, big_on_left=False, seed=2) for (lb, sb) in combos]
    rows.append(("row1b: same attributes, big on RIGHT (relation flipped)", imgs))

    # 行2：固定 small 物体，只改 BIG 颜色
    imgs = []
    for bh in range(10):
        lab = _rel_to_label(0, bh, 0, 6, 2, REL_BIG_SIZE, REL_SMALL_SIZE)  # 左BIG变color, 右蓝球SMALL
        imgs.append(render_scene_rel(lab, rng=np.random.default_rng(3)))
    rows.append(("row2: change BIG color (big=cube left, small=blue sphere right)", imgs))

    # 行3：同一 (hue,shape) 分别在 SMALL / BIG 下渲染（确认大小可辨）
    imgs = []
    for (h, s) in [(0, 0), (3, 2), (6, 3), (8, 1)]:
        # 左小 右大：分别取左/右框来看两种尺寸
        lab_small_left = _rel_to_label(1, 5, 2, h, s, REL_BIG_SIZE, REL_SMALL_SIZE)  # 右BIG, 左=小(h,s)
        lab_big_left = _rel_to_label(0, h, s, 5, 2, REL_BIG_SIZE, REL_SMALL_SIZE)     # 左BIG(h,s)
        imgs.append(render_scene_rel(lab_small_left, rng=np.random.default_rng(4)))
        imgs.append(render_scene_rel(lab_big_left, rng=np.random.default_rng(4)))
    rows.append(("row3: same (hue,shape) at SMALL(size4, left) vs BIG(size7, left) pairs", imgs))

    # 行4：G2 样例（BIG 槽用"留出"的东西；随 systematic 模式变化）
    imgs = []
    if args.mode == "big_hue_shape":
        cnt = big_slot_counter_pairs(args.big_shapes_per_hue)
        sample = [p for p in cnt if p[0] in (0, 3, 6, 9)][:4]
        for i, (bh, bsh) in enumerate(sample):
            bs = i % 2
            lab = _rel_to_label(bs, bh, bsh, 6, 2, REL_BIG_SIZE, REL_SMALL_SIZE)
            imgs.append(render_scene_rel(lab, rng=np.random.default_rng(5)))
        rows.append(("row4 (rel2): G2 samples — BIG slot uses COUNTER (hue,shape) pairs "
                     "(never appeared as BIG)", imgs))
    else:
        for i, (bh, bsh) in enumerate([(7, 2), (8, 0), (9, 3), (7, 1)]):
            bs = i % 2
            lab = _rel_to_label(bs, bh, bsh, 6, 2, REL_BIG_SIZE, REL_SMALL_SIZE)
            imgs.append(render_scene_rel(lab, rng=np.random.default_rng(5)))
        rows.append(("row4: G2 samples — BIG slot uses HELDOUT colors (purple/magenta/pink)", imgs))

    _render_grid(rows, args.out)
    print(f"saved {args.out}")

    # ---------------- SizeAwareJudge 校准（真值图当查询，应≈100%）----------------
    split = build_relational_split(n_train=60, n_val=20,
                                   n_test_seen=40, n_test_heldout=40, seed=0,
                                   systematic=args.mode,
                                   big_shapes_per_hue=args.big_shapes_per_hue,
                                   check_coverage=False)
    cal = calibrate_judge_rel(split)
    print(f"[judge 校准] n={cal['n']}  both_acc={cal['both_acc']:.4f}  "
          f"left_acc={cal['left_acc']:.4f}  right_acc={cal['right_acc']:.4f}")
    print(f"    size acc: left={cal['left_size_acc']:.4f} right={cal['right_size_acc']:.4f}  "
          f"hue: L={cal['left_hue_acc']:.4f} R={cal['right_hue_acc']:.4f}  "
          f"shape: L={cal['left_shape_acc']:.4f} R={cal['right_shape_acc']:.4f}")
    assert cal["calibrated_ok"], \
        f"SizeAwareJudge 在真值图上校准未达 99%（both={cal['both_acc']:.4f}），判级器有 bug"

    # ---------------- 额外：尺寸可辨性专项（同 (h,s) size4 vs size7 必须判对 size）----------------
    judge = SizeAwareJudge(res=64)
    probe_labs, probe_imgs = [], []
    for _ in range(30):
        h = int(rng.integers(0, 10)); s = int(rng.integers(0, 4)); bs = int(rng.integers(0, 2))
        lab = _rel_to_label(bs, h, s,
                            int(rng.integers(0, 10)), int(rng.integers(0, 4)),
                            REL_BIG_SIZE, REL_SMALL_SIZE)
        probe_labs.append(lab)
        probe_imgs.append(render_scene_rel(lab, rng=rng))
    sc = judge.score(np.stack(probe_imgs), np.array(probe_labs))
    print(f"[尺寸专项] n=30 both={sc['both_acc']:.3f} "
          f"L_size={sc['left_size_acc']:.3f} R_size={sc['right_size_acc']:.3f}")
    assert sc["left_size_acc"] >= 0.99 and sc["right_size_acc"] >= 0.99, \
        "判级器无法稳定区分 BIG/SMALL 尺寸，请增大尺寸差"

    print("\nALL PREVIEW CHECKS PASSED")


def render_scene_rel_raw_wrap(lb, sb, big_on_left, seed):
    """lb=(hue,shape,size) 是 BIG 物体, sb=(hue,shape,size) 是 SMALL 物体。

    big_on_left=True → BIG 画在左；False → BIG 画在右（关系翻转）。
    """
    from pi.data.relational import render_scene_rel_raw
    if big_on_left:
        left, right = lb, sb
    else:
        left, right = sb, lb
    return render_scene_rel_raw(left[0], left[1], left[2], right[0], right[1], right[2],
                                rng=np.random.default_rng(seed))


if __name__ == "__main__":
    main()
