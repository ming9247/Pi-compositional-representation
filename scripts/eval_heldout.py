"""A 类留出组合双门槛（G1 / G2）评估。

预登记口径（docs/02 §6、§5 + docs/04 §5.4）：
- "留出组合准确率" = 每个留出组合生成若干张，文本中指定的**所有**因子同时
  正确的比例。这里指定因子 = object_hue + shape 两个（该组合固定值）。
- G1（已见组合，证明学会了因子）：10 组非留出组合准确率应 **> 90%**。
- G2（差异可测）：10 组 A 类留出组合准确率应落在 **10%–50%** 区间。
  太高→留出比例不够；太低→数据/步数不够。

判级复用 pi.eval.metrics 的 reference_nn_accuracy（参考真值图近邻），
对 object_hue 与 shape 各跑一次，取"两者同时判对"为命中（prereg 的
"所有指定因子同时正确"）。颜色因子走 `reference_nn_accuracy` 而非
classify_colors？—— 见下"判级说明"。

判级说明
--------
任务允许并鼓励调用 :func:`reference_nn_accuracy` 仅判 object_hue 与 shape。
它内部对像素因子用参考真值图近邻、对颜色因子其实也可以走同一参考近邻
（colors 用 region-mask 取色判级是 classify_colors 的分支；reference_nn_accuracy
**不区分**颜色/像素因子，一律用"其他因子=base 的 N_f 张真值图"做近邻判级）。
为诚实并贴近已有管线，两种判级都提供：
  · --judge-nn （默认）：object_hue 与 shape 都用 reference_nn_accuracy。
  · --judge-color：object_hue 走 classify_colors（区域取色 + hue 方向），shape 走 nn。
删除后据此打印准确率。

用法::

    & $py scripts\\eval_heldout.py --ckpt D:\\Pi\\runs\\gen_ho\\gen.pt `
        --tokenizer D:\\Pi\\runs\\tokenizer_ho\\tokenizer.pt `
        --outdir D:\\Pi\\runs\\heldout\\eval_ho --omit `
        --seeds 0 1 2 --manifest D:\\Pi\\runs\\heldout\\heldout_manifest.json

训练完成后（GPU 空闲时）由 Lead 运行；本脚本在 CPU 上也只做判级，不训练。
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, r"D:\Pi")

from pi.data.shapes3d import (  # noqa: E402
    FACTOR_NAMES, FACTOR_SIZES, HUE_NAMES, SHAPE_NAMES,
    factor_dict, render_text,
)
from pi.eval import metrics as M  # noqa: E402
from pi.utils.common import device, set_seed  # noqa: E402
from scripts.sample import decode, load_models, sample  # noqa: E402
import scripts.eval_factors as EF  # noqa: E402
build_prompt = EF.build_prompt
_jsonify = EF._jsonify


def gen_group(tok, model, vocab, mu_s, sd_s, dev, cfg6, steps, cfg_scale, seeds):
    """对单一条件配置 cfg6 生成 samples 张图（每 seed 一张）。返回 (S,64,64,3) float32。"""
    import torch
    per = []
    with torch.no_grad():
        for s in seeds:
            prompt = build_prompt(cfg6)
            z = sample(model, vocab, [prompt], mu_s, sd_s, dev, steps=steps,
                       cfg_scale=cfg_scale, seed=int(s))
            imgs = decode(tok, z, 64)                       # (1,3,64,64)
            arr = imgs.permute(0, 2, 3, 1).float().cpu().numpy()
            per.append(arr[0])
    return np.stack(per)                                    # (S,64,64,3)


def judge_oh_shape(imgs, base_cfg, oh_true, sh_true, grid,
                   judge_mode, palette):
    """判 object_hue 与 shape 是否同时判对。返回 (n,) bool 命中，及两个因子的预测。"""
    # object_hue：参考 = object_hue 扫 10 档、其他因子=base_cfg（含 shape=sh_true）
    if judge_mode == "color":
        cols = M.classify_colors(imgs, palette=palette, grid=grid,
                                 base=tuple(base_cfg[:3]))
        pred_oh = np.asarray(cols["object_hue"], dtype=np.int64)
    else:
        r_oh = M.reference_nn_accuracy(imgs, base_cfg, "object_hue",
                                       true_levels=np.full(len(imgs), oh_true, dtype=np.int64),
                                       grid=grid)
        pred_oh = np.asarray(r_oh["preds"], dtype=np.int64)
    # shape：参考 = shape 扫 4 档、其他因子=base_cfg（含 object_hue=oh_true）
    r_sh = M.reference_nn_accuracy(imgs, base_cfg, "shape",
                                   true_levels=np.full(len(imgs), sh_true, dtype=np.int64),
                                   grid=grid)
    pred_sh = np.asarray(r_sh["preds"], dtype=np.int64)
    hit = (pred_oh == oh_true) & (pred_sh == sh_true)
    return hit, pred_oh, pred_sh


def paired_bootstrap(acc_h, acc_s, B=10000, seed=0, rng=None):
    """留出 vs 已见 的**样本级配对** bootstrap：对每个组合返回若干样本，
    配对是"同一组合内"？—— 不同组合样本独立，配对应发生在**生成种子**层面。

    说明：任务是"播种对"。留出/已见各 10 组，每组内用相同 seeds 生成 N 张。
    配对 bootstrap 以"图像"为单位重采样，但在留出/已见两种条件下用**同一批随机
    抽样索引**，从而保留配对结构（即把每张图在两种条件下的命中与否当作一对）。
    """
    rng = rng or np.random.default_rng(seed)
    # 展平命中数组（长度需要相等才可逐位配对）
    n = len(acc_h)
    assert len(acc_s) == n and n > 0
    base = []
    for _ in range(B):
        i = rng.integers(0, n, size=n)
        base.append(float(acc_h[i].mean() - acc_s[i].mean()))
    base = np.array(base)
    obs = float(acc_h.mean() - acc_s.mean())
    lo, hi = np.percentile(base, [2.5, 97.5])
    return obs, float(lo), float(hi)


def _pil_grid_rows(rows, path, cell=96, label_h=14, pad=3):
    from PIL import Image, ImageDraw
    ncol = max(len(imgs) for _, imgs in rows) if rows else 1
    W = ncol * (cell + pad) - pad
    H = len(rows) * (cell + label_h + pad) - pad
    canvas = Image.new("RGB", (max(W, 10), max(H, 10)), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    for r, (label, imgs) in enumerate(rows):
        y = r * (cell + label_h + pad)
        draw.text((2, y), label, fill=(0, 0, 0))
        for c, im in enumerate(imgs):
            x = c * (cell + pad)
            arr = (np.clip(np.asarray(im, dtype=np.float32), 0, 1) * 255).astype(np.uint8)
            pil = Image.fromarray(arr).resize((cell, cell), Image.NEAREST)
            canvas.paste(pil, (x, y + label_h))
    canvas.save(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, required=True)
    ap.add_argument("--tokenizer", type=str, required=True)
    ap.add_argument("--outdir", type=str, required=True)
    ap.add_argument("--omit", action="store_true",
                    help="开启则从 manifest 读 A 类留出组合；否则用非留出组合测（G1 对照）")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--manifest", type=str, default=r"D:\Pi\runs\heldout\heldout_manifest.json")
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--cfg", type=float, default=3.0)
    ap.add_argument("--n-holdout-groups", type=int, default=10)
    ap.add_argument("--judge-mode", choices=["nn", "color"], default="nn")
    ap.add_argument("--bootstrap", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--h5", type=str, default=M.DEFAULT_H5)
    # 每组生成张数：至少 --seed × 每种子张数（这里每 seed 1 张，so samples=seeds 数量）
    ap.add_argument("--samples-per-group", type=int, default=0,
                    help="保留参数；实际 samples = len(seeds)×每 seed 生成张数（当前每 seed 1 张）")
    args = ap.parse_args()

    set_seed(args.seed)
    dev = device()
    print(f"device = {dev}")
    tok, model, vocab, mu_s, sd_s, dcfg = load_models(args.ckpt, args.tokenizer, dev)
    from scripts.eval_factors import resolve_prompt_style
    # 与训练一致的 prompt 风格（rot 或 legacy，按 ckpt 词表自动判定）
    EF._PROMPT_STYLE = resolve_prompt_style("auto", vocab)
    print(f"prompt_style = {EF._PROMPT_STYLE}")
    os.makedirs(args.outdir, exist_ok=True)

    with open(args.manifest, encoding="utf-8") as f:
        manifest = json.load(f)
    combos = [(c["object_hue"], c["shape"]) for c in manifest["heldout_object_shape"]]
    print(f"A 类留出组合（来自 manifest）= {combos}")

    # 已见组合：从 40 个组合里去掉留出的 10 组，取前 n 组（同数量种子对齐）
    all_combos = [(o, s) for o in range(10) for s in range(4)]
    seen_pool = [c for c in all_combos if c not in combos]
    seen_combo = seen_pool[:(len(combos))][:args.n_holdout_groups]
    print(f"已见组合（G1 对照，取前 {len(seen_combo)} 组）= {seen_combo}")

    grid = M.RefGrid(args.h5)
    # 条件配置固定 fl/wall/scale/orient（base），object_hue/shape 变化
    fl, wa, sc, ori = 3, 6, 4, 7     # 任意固定值；判级用同一 base_cfg（其他因子=它）
    base6 = [fl, wa, 0, sc, 0, ori]

    palette = None
    if args.judge_mode == "color":
        palette = M.build_hue_palette(grid, base=tuple(base6[:3]))

    results = {"heldout": [], "seen": []}
    all_hits_h, all_hits_s = [], []
    # ---- A 类留出组合 ----
    print("\n=== G2：A 类留出组合准确率 ===")
    for (oh, sh) in combos:
        cfg = [fl, wa, oh, sc, sh, ori]
        imgs = gen_group(tok, model, vocab, mu_s, sd_s, dev, cfg,
                         args.steps, args.cfg, args.seeds)
        hit, po, ps = judge_oh_shape(imgs, cfg, oh, sh, grid, args.judge_mode, palette)
        acc = float(hit.mean())
        all_hits_h.append(hit)
        entry = {"object_hue": oh, "color": HUE_NAMES[oh], "shape": sh,
                 "shape_name": SHAPE_NAMES[sh], "n": int(len(imgs)),
                 "accuracy": acc, "pred_oh": po.tolist(), "pred_shape": ps.tolist()}
        results["heldout"].append(entry)
        print(f"  ({HUE_NAMES[oh]:>6},{SHAPE_NAMES[sh]:<8}) acc={acc:.3f}  n={len(imgs)}")
        # 网格图（每组合一行：生成图种子 + 最近参考）
        ref_oh = grid.refs(cfg, "object_hue")
        ref_sh = grid.refs(cfg, "shape")
        rows = [(f"oh={oh}({HUE_NAMES[oh]}) sh={sh}({SHAPE_NAMES[sh]}) acc={acc:.2f}",
                 [imgs[s] for s in range(len(imgs))])]
        for s in range(min(3, len(imgs))):
            rows[-1][1].append(ref_sh[sh] if sh < len(ref_sh) else np.zeros((64, 64, 3)))
        _pil_grid_rows(rows, os.path.join(args.outdir, f"heldout_{oh}_{sh}.png"))

    # ---- 已见组合（G1） ----
    print("\n=== G1：已见组合准确率 ===")
    for (oh, sh) in seen_combo:
        cfg = [fl, wa, oh, sc, sh, ori]
        imgs = gen_group(tok, model, vocab, mu_s, sd_s, dev, cfg,
                         args.steps, args.cfg, args.seeds)
        hit, po, ps = judge_oh_shape(imgs, cfg, oh, sh, grid, args.judge_mode, palette)
        acc = float(hit.mean())
        all_hits_s.append(hit)
        entry = {"object_hue": oh, "color": HUE_NAMES[oh], "shape": sh,
                 "shape_name": SHAPE_NAMES[sh], "n": int(len(imgs)),
                 "accuracy": acc, "pred_oh": po.tolist(), "pred_shape": ps.tolist()}
        results["seen"].append(entry)
        print(f"  ({HUE_NAMES[oh]:>6},{SHAPE_NAMES[sh]:<8}) acc={acc:.3f}  n={len(imgs)}")

    acc_h = float(np.mean([r["accuracy"] for r in results["heldout"]])) if results["heldout"] else float("nan")
    acc_s = float(np.mean([r["accuracy"] for r in results["seen"]])) if results["seen"] else float("nan")

    # 样本级配对 bootstrap（展平所有组合的命中数组，逐位配对）
    _hits = np.concatenate(all_hits_h) if all_hits_h else np.zeros(0, dtype=bool)
    _hits_s = np.concatenate(all_hits_s) if all_hits_s else np.zeros(0, dtype=bool)
    n_pair = min(len(_hits), len(_hits_s))
    if n_pair >= 2:
        obs, lo, hi = paired_bootstrap(_hits[:n_pair].astype(float),
                                       _hits_s[:n_pair].astype(float),
                                       B=args.bootstrap, seed=args.seed)
    else:
        obs, lo, hi = float("nan"), float("nan"), float("nan")

    g1_ok = acc_s > 0.90 if not np.isnan(acc_s) else False
    g2_low, g2_hi = 0.10, 0.50
    g2_ok = (not np.isnan(acc_h)) and (g2_low <= acc_h <= g2_hi)

    print("\n" + "=" * 70)
    print("【双门槛判定】")
    print(f"  G1（已见组合，>90%）: acc={acc_s:.3f}  => {'✅ 通过' if g1_ok else '❌ 未过'}")
    print(f"  G2（A类留出，10%-50%）: acc={acc_h:.3f}  => {'✅ 通过' if g2_ok else '❌ 未过'}")
    print(f"\n  留出 vs 已见 均值差 = {obs:.4f}  95% CI [{lo:.4f}, {hi:.4f}]（配对 bootstrap, B={args.bootstrap}）")
    print(f"  留出样本量(每组) = {len(imgs)}；已见样本量(每组) = {len(imgs)}")
    print("=" * 70)

    payload = {
        "meta": {
            "ckpt": args.ckpt, "tokenizer": args.tokenizer,
            "base_cfg": [fl, wa, 0, sc, 0, ori],
            "steps": args.steps, "cfg_scale": args.cfg,
            "seeds": args.seeds, "judge_mode": args.judge_mode,
            "manifest": args.manifest,
            "gate_G1_accuracy_gt_09": {"seen_acc": acc_s, "pass": g1_ok},
            "gate_G2_acc_in_10_50": {"heldout_acc": acc_h, "pass": g2_ok, "range": [g2_low, g2_hi]},
            "diff_heldout_minus_seen": {"obs": obs, "ci95_low": lo, "ci95_high": hi,
                                        "bootstrap_B": args.bootstrap},
        },
        "results": results,
    }
    out_json = os.path.join(args.outdir, "heldout.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(_jsonify(payload), f, ensure_ascii=False, indent=2)
    print(f"\nJSON -> {out_json}")
    grid.close()


if __name__ == "__main__":
    main()