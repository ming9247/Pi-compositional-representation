"""单个臂 / 单个 ckpt 的「过拟合 + 多样性小扫」诊断（不改架构、不改现有脚本默认行为）。

对**任意一个** gen ckpt 计算并落 ``diag.json``：

(a) **overfit gap**：直接复用 ``scripts/diag_gen_quality.flow_mse_curve``——
    用 tokenizer 把 train / val 编码成基元潜变量 z，按 train_gen.py 的
    flow-matching 定义在 t∈{0.1..0.9} 上各抽 4 次 z0 算 MSE，报 train vs val 的
    gap（及 gap_rel）。

(b) **多样性小扫**：8 个固定 prompt × seeds{0..5}，cfg=3.0，steps=60 →
    pix_div / Vendi / Recall / Precision / sharpness（复用
    ``scripts/diag_gen_quality.sweep_metrics`` 与 ``pi.eval.diversity``）。

**关键：必须量到与该 ckpt 训练时同一个数据池**。做法是提供与 ``train_gen.py``
完全相同的数据池参数（``--preset`` / ``--n`` / ``--seed``）：
- 用 ``ShapesConfig(subset_size=--n, seed=--seed)``；若给了 ``--preset`` 就设
  ``cfg.preset_indices = np.load(preset)`` → 与训练时 **同样的 train/val 切分**
  （ShapesSubset 用 ``pool_split(len(pool), cfg.seed, val_frac)``）。
- 所以：**训练用了 --preset，诊断也必须传同一个 --preset**，并保持 --seed 与训练
  的 --seed/--pool_seed 一致；训练没给 --preset（用 prepare_subset 随机池）时，
  诊断传相同的 --n / --seed 即可。

用法::

    # 基线臂（nested 3000 池）训练完后的诊断
    & $py scripts\\diag_div_arm.py `
        --ckpt D:\\Pi\\runs\\div_arms\\base3k\\gen.pt `
        --tokenizer D:\\Pi\\runs\\tokenizer_3000\\tokenizer.pt `
        --preset D:\\Pi\\runs\\div_arms\\pool_idx_3000.npy --n 3000 --seed 0 `
        --outdir D:\\Pi\\runs\\div_arms\\base3k

    # 只做 import / 参数解析 / 数据池构建的干跑（不采样、不计 overfit，需 GPU 的活省掉）
    & $py scripts\\diag_div_arm.py --ckpt ... --outdir ... --preset ... --dry-run
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, r"D:\Pi")

# Windows 控制台常为 GBK，打印 ×/⊂ 等符号会 UnicodeEncodeError；统一按 UTF-8 输出。
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:  # noqa: BLE001
    pass

from pi.data.shapes3d import ShapesConfig, ShapesSubset  # noqa: E402
from pi.eval import diversity as DV  # noqa: E402
from pi.eval import metrics as M  # noqa: E402
from pi.utils.common import device, set_seed  # noqa: E402
from scripts.sample import load_models  # noqa: E402

# 复用 diag_gen_quality 里已验证的组件（严格同一口径）
from scripts.diag_gen_quality import (  # noqa: E402
    PROMPT_CFGS,
    _jsonify,
    build_prompt,
    encode_dataset,
    encode_texts,
    flow_mse_curve,
    gen_group,
    sweep_metrics,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, required=True)
    ap.add_argument("--tokenizer", type=str, default=r"D:\Pi\runs\tokenizer_3000\tokenizer.pt")
    ap.add_argument("--outdir", type=str, required=True,
                    help="输出目录（diag.json 写到这里）")
    ap.add_argument("--preset", type=str, default="",
                    help="h5 行号池 .npy（与 train_gen.py --preset 相同）。"
                         "留空=用 prepare_subset 随机池（须用 --n/--seed 对齐训练）")
    ap.add_argument("--n", type=int, default=3000,
                    help="数据集池大小（无 preset 时生效；须与 ckpt 训练 --n 一致）")
    ap.add_argument("--seed", type=int, default=0,
                    help="池种子（= 训练 --seed/--pool_seed）+ 全局种子；须与训练一致")
    ap.add_argument("--h5", type=str, default=M.DEFAULT_H5)
    ap.add_argument("--cfg", type=float, default=3.0, help="多样性小扫的 CFG（固定 3.0）")
    ap.add_argument("--steps", type=int, default=60, help="采样步数（固定 60）")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4, 5])
    ap.add_argument("--overfit-t", nargs="+", type=float,
                    default=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
    ap.add_argument("--overfit-draws", type=int, default=4)
    ap.add_argument("--skip-overfit", action="store_true")
    ap.add_argument("--dry-run", action="store_true",
                    help="只加载模型+构建数据池并打印 shapes，不采样/不计 overfit（CPU 预检用）")
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    set_seed(args.seed)
    dev = device()
    print(f"device = {dev}")
    t0 = time.time()

    # ---- 模型 ----
    tok, model, vocab, mu_s, sd_s, dcfg = load_models(args.ckpt, args.tokenizer, dev)
    print(f"ckpt = {args.ckpt}")
    print(f"model: n_slots={dcfg.n_slots} prim_dim={dcfg.prim_dim} "
          f"dropout={getattr(dcfg, 'dropout', 0.0)}")

    # ---- 数据池：与训练同口径 ----
    cfg_ds = ShapesConfig(subset_size=args.n, seed=args.seed)
    if args.preset:
        cfg_ds.preset_indices = np.load(args.preset)
        print(f"preset = {args.preset}  ({len(cfg_ds.preset_indices)} 行)")
    else:
        print(f"pool = prepare_subset(subset_size={args.n}, seed={args.seed})")
    ds_tr = ShapesSubset(cfg_ds, train=True, split="train")
    ds_va = ShapesSubset(cfg_ds, train=False, split="val")
    print(f"  dataset pool: train={len(ds_tr)} val={len(ds_va)}")

    grid = M.RefGrid(args.h5)
    palette = M.build_hue_palette(grid, base=(0, 3, 6))
    prompt_texts = [build_prompt(c) for c in PROMPT_CFGS]
    print(f"prompts = {len(prompt_texts)}  cfg={args.cfg}  steps={args.steps}  seeds={args.seeds}")

    if args.dry_run:
        print("[dry-run] 跳过 overfit 与采样；仅验证 import / 参数 / 数据池构建。")
        grid.close()
        print(f"[dry-run] OK in {time.time() - t0:.1f}s")
        return

    # ---------- (a) 过拟合 ----------
    overfit = {}
    if not args.skip_overfit:
        print("\n[1/2] 过拟合检查：编码 train/val 并用 tokenizer 潜变量算 flow-matching MSE ...")
        Ztr, lab_tr = encode_dataset(tok, ds_tr, dev)
        Zva, lab_va = encode_dataset(tok, ds_va, dev)
        ids_tr, msk_tr = encode_texts(vocab, lab_tr, dcfg.text_len)
        ids_va, msk_va = encode_texts(vocab, lab_va, dcfg.text_len)
        tr_curve = flow_mse_curve(model, Ztr, ids_tr, msk_tr, mu_s, sd_s,
                                  args.overfit_t, args.overfit_draws, dev)
        va_curve = flow_mse_curve(model, Zva, ids_va, msk_va, mu_s, sd_s,
                                  args.overfit_t, args.overfit_draws, dev)
        gaps = [v - t for v, t in zip(va_curve, tr_curve)]
        overfit = {
            "n_train": int(len(ds_tr)),
            "n_val": int(len(ds_va)),
            "t_grid": [float(x) for x in args.overfit_t],
            "train_mse": [float(x) for x in tr_curve],
            "val_mse": [float(x) for x in va_curve],
            "gap": [float(x) for x in gaps],
            "train_mse_mean": float(np.mean(tr_curve)),
            "val_mse_mean": float(np.mean(va_curve)),
            "gap_mean": float(np.mean(gaps)),
            "gap_rel": float(np.mean(gaps) / max(np.mean(tr_curve), 1e-9)),
            "val_over_train_ratio": float(np.mean(va_curve) / max(np.mean(tr_curve), 1e-9)),
            "text_protocol": "统一完整文本 render_text(omit_prob=0)",
            "n_z0_draws": int(args.overfit_draws),
            "z_dim": "K=32, prim_dim=20",
        }
        print(f"  train_mse_mean={overfit['train_mse_mean']:.4f} "
              f"val_mse_mean={overfit['val_mse_mean']:.4f} gap_mean={overfit['gap_mean']:.4f} "
              f"(rel {overfit['gap_rel']*100:.1f}%, val/train={overfit['val_over_train_ratio']:.2f}×)")

    # ---------- (b) 多样性小扫（单组 cfg×steps） ----------
    print(f"\n[2/2] 多样性小扫：8 prompt × {len(args.seeds)} seeds @ cfg={args.cfg} steps={args.steps} ...")
    per_seed = [gen_group(model, vocab, tok, prompt_texts, mu_s, sd_s, dev,
                          args.cfg, args.steps, int(sd)) for sd in args.seeds]
    groups = {(float(args.cfg), int(args.steps)): np.concatenate(per_seed, axis=0)}

    # 真实 val 特征（原始 feature_proxy）+ 固定 RBF 带宽（真 val 两两平方距离中位数）
    raw_va = DV.feature_proxy(ds_va.imgs.astype(np.float32) / 255.0)
    vsq = DV._sqdist(raw_va, raw_va)
    off = vsq[~np.eye(len(raw_va), dtype=bool)]
    vendi_sigma2 = float(np.median(off[off > 1e-12])) if off.size else 1.0
    val_imgs_f = ds_va.imgs.astype(np.float32) / 255.0
    sharp_real_val = float(DV.sharpness(val_imgs_f)["mean"])
    pixdiv_real_val = float(DV.pairwise_diversity(val_imgs_f, "l1")["mean"])
    vendi_real_val = float(DV.vendi_score(raw_va, sigma2=vendi_sigma2))
    print(f"  real val: sharp={sharp_real_val:.2f} pixdiv={pixdiv_real_val:.2f} "
          f"vendi={vendi_real_val:.2f}  vendi_sigma2={vendi_sigma2:.4f}")

    rows = sweep_metrics(groups, PROMPT_CFGS, len(args.seeds), raw_va,
                         grid, palette, vendi_sigma2=vendi_sigma2)
    row = rows[0]

    # ---------- 汇总 ----------
    diag = {
        "meta": {
            "ckpt": args.ckpt,
            "tokenizer": args.tokenizer,
            "device": str(dev),
            "preset": args.preset,
            "n_pool": int(args.n),
            "seed": int(args.seed),
            "n_train": int(len(ds_tr)),
            "n_val": int(len(ds_va)),
            "val_frac": float(cfg_ds.val_frac),
            "prompt_cfgs": [list(c) for c in PROMPT_CFGS],
            "prompt_texts": prompt_texts,
            "sweep": {"cfg": float(args.cfg), "steps": int(args.steps),
                      "seeds": [int(s) for s in args.seeds]},
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "elapsed_sec": round(time.time() - t0, 1),
            "feature_proxy": "8x8 avgpool RGB + grad mag(16) + grad ori(8) hist; "
                             "ORACLE 代理特征，绝对数不跨数据集比",
            "pool_note": "val = ShapesSubset(train=False) 的 pool_split；与训练同口径需 "
                         "同一 --preset / --n / --seed",
        },
        "overfit": overfit,
        "diversity": {
            "row": row,
            "vendi_sigma2": float(vendi_sigma2),
            "real_val_reference": {
                "sharpness": sharp_real_val,
                "pixel_diversity": pixdiv_real_val,
                "vendi": vendi_real_val,
                "n_val": int(len(raw_va)),
            },
        },
    }
    out_json = os.path.join(args.outdir, "diag.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(_jsonify(diag), f, ensure_ascii=False, indent=2)
    print("saved", out_json)
    grid.close()
    print(f"\nDONE in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
