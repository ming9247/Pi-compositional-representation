"""部分条件（partial conditioning）与"求交/组合"测试 —— v0.5 第二步验收。

## 为什么这样设计（重要方法学）

`pi.eval.metrics.classify_factors` 要求 `base_cfg == 生成时条件`；而"部分条件"下
**未指定因子本来就是自由的**，base 天然对不上 → 用它判几何因子会把"自由的"误判成
"没跟上"（评测文档 §4.1 实测 orientation 1.0→0.13）。

所以本脚本只用**与 base 无关**的稳健证据：

1. **颜色因子**：`classify_colors`（固定相机区域取色 + hue 方向判级），真实图上
   floor/wall=1.00、object=0.85，和 base 无关 → 可直接判"颜色约束是否被满足"。
2. **多样性**：同一 prompt 换种子生成 N 张，算**两两像素平均绝对差（×255）**。
   - 全条件 prompt（6 因子都给）→ 多样性应**低**（几乎唯一答案）
   - 部分条件 prompt（只给 1 个因子）→ 多样性应**高**（其余因子自由）
   这条不需要任何 oracle，且正好刻画"文本 = 选取子流形 vs 补全唯一点"。
3. **求交/组合**：c1 只给物体色、c2 只给地面色，求交后应**同时**满足两个颜色约束；
   对比"仅 c1 / 仅 c2"作为上下界。

形状/朝向/尺寸的部分条件只做**定性网格**（图已能说明），不强行给不可信的判级数字。

用法
----
& $py scripts\test_partial.py --ckpt D:\Pi\runs\gen_3000_partial\gen.pt ^
    --tokenizer D:\Pi\runs\tokenizer_3000\tokenizer.pt ^
    --outdir D:\Pi\runs\eval\gen_3000_partial --n_seeds 6
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, r"D:\Pi")
from pi.data.shapes3d import HUE_NAMES, SHAPE_NAMES, SIZE_NAMES, render_selective
from pi.utils.common import device
from scripts.sample import decode, load_models, sample, sample_multi, save_grid

FACTOR_KEYS = ["floor_hue", "wall_hue", "object_hue", "scale", "shape", "orientation"]
BASE = dict(floor_hue=3, wall_hue=5, object_hue=2, scale=4, shape=1, orientation=7)


def prompt(cfg, keep=None):
    return render_selective(cfg, keep)


def pairwise_div(imgs):
    """imgs: (N,64,64,3) float∈[0,1] → 两两平均绝对差 ×255（灰度级）。N<2 返回 0。"""
    imgs = np.asarray(imgs, dtype=np.float32)
    n = len(imgs)
    if n < 2:
        return 0.0
    ds = []
    for i in range(n):
        for j in range(i + 1, n):
            ds.append(np.abs(imgs[i] - imgs[j]).mean() * 255.0)
    return float(np.mean(ds))


def get_color_classifier():
    try:
        from pi.eval.metrics import classify_colors, default_grid
        grid = default_grid()
        return classify_colors, grid
    except Exception as e:
        print(f"[warn] classify_colors 不可用（{e}），只出图与多样性")
        return None, None


def colors_of(imgs, cc, grid):
    """返回 dict[color factor] -> (N,) 预测 hue。"""
    out = cc(imgs, grid=grid)
    return {k: np.asarray(out[k]) for k in ("floor_hue", "wall_hue", "object_hue")}


# ---------------------------------------------------------------------------
# A. 部分条件：指定因子准确率（颜色）+ 未指定因子多样性（像素）
# ---------------------------------------------------------------------------
def test_partial(model, vocab, tok, mu_s, sd_s, dev, outdir, n_seeds, cc, grid, args):
    # (名字, 保留集合, 目标覆盖, 里面哪些是可判的颜色因子)
    cases = [
        ("only_object_color", {"obj_hue"}, dict(object_hue=0), "object"),
        ("only_floor_color", {"floor"}, dict(floor_hue=6), "floor"),
        ("only_wall_color", {"wall"}, dict(wall_hue=8), "wall"),
        ("only_shape", {"shape"}, dict(shape=2), None),
        ("only_scale", {"size"}, dict(scale=7), None),
        ("only_orientation", {"orient"}, dict(orientation=0), None),
        ("obj_plus_shape", {"obj_hue", "shape"}, dict(object_hue=0, shape=0), "object"),
        ("floor_plus_wall", {"floor", "wall"}, dict(floor_hue=2, wall_hue=5), "floor"),
    ]
    results = {}
    for name, keep, ov, color_role in cases:
        cfg = dict(BASE); cfg.update(ov)
        text = prompt(cfg, keep)
        z = sample(model, vocab, [text] * n_seeds, mu_s, sd_s, dev, steps=args.steps,
                   cfg_scale=args.cfg, seed=args.seed)
        imgs = decode(tok, z, 64).permute(0, 2, 3, 1).cpu().numpy()
        save_grid([imgs[i] for i in range(len(imgs))],
                  os.path.join(outdir, f"partial_{name}.png"))
        rec = {"text": text, "keep": sorted(keep),
               "target": {k: int(v) for k, v in ov.items()},
               "pixel_diversity": pairwise_div(imgs)}
        if cc is not None and color_role is not None:
            cols = colors_of(imgs, cc, grid)
            tgt = rec["target"]
            acc = {}
            for f, v in tgt.items():
                if f in cols:
                    acc[f] = float((cols[f] == int(v)).mean())
            rec["specified_color_accuracy"] = acc
            if acc:
                rec["specified_mean"] = float(np.mean(list(acc.values())))
        results[name] = rec
        print(f"[A] {name:20s} text={text!r}  diversity={rec['pixel_diversity']:.1f}", end="")
        if "specified_mean" in rec:
            print(f"  color_acc={rec['specified_mean']:.2f} {rec['specified_color_accuracy']}")
        else:
            print()
    return results


# ---------------------------------------------------------------------------
# B. 对照：全条件 vs 部分条件 的多样性
# ---------------------------------------------------------------------------
def test_diversity_control(model, vocab, tok, mu_s, sd_s, dev, outdir, n_seeds, args):
    full_text = prompt(BASE, None)       # 6 因子全给
    partial_text = prompt(BASE, {"obj_hue"})  # 只给物体色
    rec = {}
    for tag, text in (("full", full_text), ("partial", partial_text)):
        z = sample(model, vocab, [text] * n_seeds, mu_s, sd_s, dev, steps=args.steps,
                   cfg_scale=args.cfg, seed=args.seed + 100)
        imgs = decode(tok, z, 64).permute(0, 2, 3, 1).cpu().numpy()
        save_grid([imgs[i] for i in range(len(imgs))],
                  os.path.join(outdir, f"diversity_{tag}.png"))
        rec[tag] = {"text": text, "pixel_diversity": pairwise_div(imgs)}
        print(f"[div] {tag:8s} diversity={rec[tag]['pixel_diversity']:.2f}  text={text!r}")
    rec["ratio_partial_over_full"] = rec["partial"]["pixel_diversity"] / max(
        rec["full"]["pixel_diversity"], 1e-6)
    print(f"[div] partial/full = {rec['ratio_partial_over_full']:.2f}x  (>1 = 部分条件打开了多样性)")
    return rec


# ---------------------------------------------------------------------------
# C. 求交 / 组合（用可靠的颜色因子做定量）
# ---------------------------------------------------------------------------
def test_compose(model, vocab, tok, mu_s, sd_s, dev, outdir, n_seeds, cc, grid, args):
    # c1 只给一个颜色约束，c2 只给另一个；求交应同时满足
    combos = [
        ("obj_red__floor_green", {"obj_hue"}, dict(object_hue=0), {"floor"}, dict(floor_hue=3),
         [("object_hue", 0), ("floor_hue", 3)]),
        ("obj_blue__wall_yellow", {"obj_hue"}, dict(object_hue=5), {"wall"}, dict(wall_hue=2),
         [("object_hue", 5), ("wall_hue", 2)]),
        ("floor_cyan__wall_magenta", {"floor"}, dict(floor_hue=5), {"wall"}, dict(wall_hue=8),
         [("floor_hue", 5), ("wall_hue", 8)]),
        ("floor_orange__obj_red", {"floor"}, dict(floor_hue=1), {"obj_hue"}, dict(object_hue=0),
         [("floor_hue", 1), ("object_hue", 0)]),
    ]
    results = {}
    for name, k1, o1, k2, o2, checks in combos:
        cfg1 = dict(BASE); cfg1.update(o1)
        cfg2 = dict(BASE); cfg2.update(o2)
        t1, t2 = prompt(cfg1, k1), prompt(cfg2, k2)
        n = min(n_seeds, 6)
        rows, tags = [], []
        for s in range(n):
            z1 = sample(model, vocab, [t1], mu_s, sd_s, dev, steps=args.steps,
                        cfg_scale=args.cfg, seed=args.seed + s)
            z2 = sample(model, vocab, [t2], mu_s, sd_s, dev, steps=args.steps,
                        cfg_scale=args.cfg, seed=args.seed + s)
            zi = sample_multi(model, vocab, [[t1], [t2]], mu_s, sd_s, dev,
                              steps=args.steps, cfg_scale=args.cfg, seed=args.seed + s)
            rows += [z1, z2, zi]
        zcat = torch.cat(rows, dim=0)
        imgs = decode(tok, zcat, 64).permute(0, 2, 3, 1).cpu().numpy()
        save_grid([imgs[i] for i in range(len(imgs))],
                  os.path.join(outdir, f"compose_{name}.png"))
        # 每 3 张一组 = [仅c1, 仅c2, c1∩c2]
        i1 = imgs[0::3]; i2 = imgs[1::3]; ii = imgs[2::3]
        rec = {"c1": t1, "c2": t2, "checks": checks}
        if cc is not None:
            c1 = colors_of(i1, cc, grid); c2 = colors_of(i2, cc, grid); ci = colors_of(ii, cc, grid)
            def acc(cols, checks):
                return {f: float((cols[f] == v).mean()) for f, v in checks if f in cols}
            rec["acc_c1_only"] = acc(c1, checks)
            rec["acc_c2_only"] = acc(c2, checks)
            rec["acc_intersection"] = acc(ci, checks)
            rec["inter_mean"] = float(np.mean(list(rec["acc_intersection"].values())))
            rec["inter_min"] = float(np.min(list(rec["acc_intersection"].values())))
            print(f"[B] {name:26s} c1={t1!r} c2={t2!r}")
            print(f"     仅c1 {rec['acc_c1_only']}  仅c2 {rec['acc_c2_only']}  求交 {rec['acc_intersection']}")
        results[name] = rec
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, required=True)
    ap.add_argument("--tokenizer", type=str, required=True)
    ap.add_argument("--outdir", type=str, required=True)
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--cfg", type=float, default=3.0)
    ap.add_argument("--seed", type=int, default=40)
    ap.add_argument("--n_seeds", type=int, default=6)
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    dev = device()
    tok, model, vocab, mu_s, sd_s, dcfg = load_models(args.ckpt, args.tokenizer, dev)
    cc, grid = get_color_classifier()

    res_a = test_partial(model, vocab, tok, mu_s, sd_s, dev, args.outdir, args.n_seeds,
                         cc, grid, args)
    res_d = test_diversity_control(model, vocab, tok, mu_s, sd_s, dev, args.outdir,
                                   args.n_seeds, args)
    res_b = test_compose(model, vocab, tok, mu_s, sd_s, dev, args.outdir, args.n_seeds,
                         cc, grid, args)

    out = {"ckpt": args.ckpt, "partial": res_a, "diversity_control": res_d, "compose": res_b}
    with open(os.path.join(args.outdir, "partial_compose.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print("saved", os.path.join(args.outdir, "partial_compose.json"))

    print("\n== 汇总 ==")
    print(f"  多样性对比 partial/full = {res_d['ratio_partial_over_full']:.2f}x")
    if cc is not None:
        vals = [r["specified_mean"] for r in res_a.values() if "specified_mean" in r]
        if vals:
            print(f"  部分条件：指定颜色因子平均准确率 = {np.mean(vals):.3f}")
        vals = [r["inter_mean"] for r in res_b.values() if "inter_mean" in r]
        if vals:
            print(f"  求交：指定颜色因子平均准确率 = {np.mean(vals):.3f}")


if __name__ == "__main__":
    main()
