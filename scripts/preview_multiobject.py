"""多物体绑定任务的数据预览 + 完整性校验（CPU 即可，几秒）。

产出 runs/multiobject/preview.png，四行分别只改：
  1) 左物体颜色   2) 左物体形状   3) 右物体颜色   4) 右物体形状
并校验：
  · 文本唯一（不同 (hue,shape) 组合 → 不同文本）
  · 无 <unk>（词表覆盖所有用到的词）
  · 因子覆盖（10 hue / 4 shape 都能被文本正确表达）

用法::

    & $py scripts\\preview_multiobject.py
"""

from __future__ import annotations

import os
import sys

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, r"D:\Pi")
from pi.data.multiobject import (  # noqa: E402
    MO_CY, MO_LEFT_CX, MO_RIGHT_CX,
    MO_FACTOR_SIZES, MO_HUE_N, MO_SHAPE_N,
    build_mo_vocab, calibrate_judge, render_scene, render_text_mo,
)
from pi.data.shapes3d import HUE_NAMES, SHAPE_NAMES  # noqa: E402

OUT = r"D:\Pi\runs\multiobject\preview.png"
CELL = 96
LABEL_H = 15
PAD = 3


def _row(label, imgs):
    """把一行图像 (列表 of (64,64,3) float) 缩放到 CELL。"""
    return label, imgs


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
    rng = np.random.default_rng(0)
    vocab = build_mo_vocab()
    print(f"vocab size = {len(vocab)}  itos = {vocab.itos}")

    # ---------------- 文本完整性校验 ----------------
    texts = {}
    unk_hits = []
    for h in range(MO_HUE_N):
        for s in range(MO_SHAPE_N):
            # 固定右物体为 (5,2)（青球），只让左物体扫遍 (h,s)
            lab = [h, s, 5, 2, 4, 7]
            t = render_text_mo(lab, 0.0, None)
            ids, mask = vocab.encode(t, max_len=24)
            assert 1 not in ids, f"文本含 <unk>：{t}"
            if ids.count(1) or (1 in ids):
                unk_hits.append(t)
            texts[(h, s)] = t
    n_unique = len(set(texts.values()))
    assert n_unique == MO_HUE_N * MO_SHAPE_N, \
        f"左物体 40 个组合只产生 {n_unique} 种唯一文本（应 40）"
    print(f"[OK] 左物体 40 组 (hue,shape) → 40 种唯一文本，无 <unk>")

    # 右物体也扫一遍
    texts_r = set()
    for h in range(MO_HUE_N):
        for s in range(MO_SHAPE_N):
            texts_r.add(render_text_mo([0, 0, h, s, 4, 7], 0.0, None))
    assert len(texts_r) == 40, f"右物体 40 组只产生 {len(texts_r)} 种唯一文本"
    print(f"[OK] 右物体 40 组 (hue,shape) → 40 种唯一文本")

    # omit_prob 下仍不含 <unk>（抽查）
    rng2 = np.random.default_rng(7)
    for _ in range(200):
        lab = [int(rng2.integers(0, 10)), int(rng2.integers(0, 4)),
               int(rng2.integers(0, 10)), int(rng2.integers(0, 4)), 4, 7]
        t = render_text_mo(lab, 0.4, rng2)
        ids, _ = vocab.encode(t, max_len=24)
        assert 1 not in ids, f"omit 文本含 <unk>：{t}"
    print("[OK] omit_prob=0.4 随机 200 条文本无 <unk>")

    # 因子覆盖
    hue_cover = len({texts[(h, 0)].split()[1] for h in range(10)})
    shape_cover = len({texts[(0, s)].split()[2] for s in range(4)})
    assert hue_cover == 10 and shape_cover == 4, f"因子覆盖 {hue_cover}/{shape_cover}"
    print(f"[OK] 因子覆盖：左色 10/10，左形 4/4")

    # ---------------- 出预览图：四行单因子扫描 ----------------
    rows = []
    base = dict(lh=5, ls=0, rh=2, rs=2)         # 固定：左青立方、右黄球

    # 1) 只改左色
    imgs = []
    for h in range(10):
        im = render_scene(h, base["ls"], base["rh"], base["rs"], rng=default_rng_safe(1))
        imgs.append(im)
    rows.append(_row("row1: change LEFT color (left shape=cube, right=yellow sphere)", imgs))

    # 2) 只改左形
    imgs = []
    for s in range(4):
        imgs.append(render_scene(base["lh"], s, base["rh"], base["rs"], rng=default_rng_safe(2)))
    rows.append(_row("row2: change LEFT shape (left color=cyan)", imgs))

    # 3) 只改右色
    imgs = []
    for h in range(10):
        imgs.append(render_scene(base["lh"], base["ls"], h, base["rs"], rng=default_rng_safe(3)))
    rows.append(_row("row3: change RIGHT color (right shape=sphere, left=cyan cube)", imgs))

    # 4) 只改右形
    imgs = []
    for s in range(4):
        imgs.append(render_scene(base["lh"], base["ls"], base["rh"], s, rng=default_rng_safe(4)))
    rows.append(_row("row4: change RIGHT shape (right color=yellow)", imgs))

    _render_grid(rows, OUT)
    print(f"saved {OUT}")

    # ---------------- judge 校准（真值图当查询，应≈100%）----------------
    cal = calibrate_judge()
    print(f"[judge 校准] n={cal['n']}  both_acc={cal['both_acc']:.4f}  "
          f"left_acc={cal['left_acc']:.4f}  right_acc={cal['right_acc']:.4f}  "
          f"calibrated_ok={cal['calibrated_ok']}")
    assert cal["calibrated_ok"], "judge 在真值图上校准未达 99%，判级器有 bug"
    print("\nALL PREVIEW CHECKS PASSED")


def default_rng_safe(seed):
    return np.random.default_rng(seed)


if __name__ == "__main__":
    main()
