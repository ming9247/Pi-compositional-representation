"""生成质量 / 多样性诊断（**不改架构、不改现有脚本默认行为**）。

回答 docs/13 §5.1：只调训练/推理配置（CFG、步数、种子），能不能把
``runs/gen_3000_full`` 的**多样性 / 质量**拉起来。

做三件事
--------
1. **过拟合检查**
   - 用 tokenizer 把 train(2940) / val(60) 编码成基元潜变量 z，按 train_gen.py
     的 flow-matching 定义（zt=(1-t)z0+t z1，回归 z1-z0）在 t 网格上算 MSE，
     报 train vs val 的 **gap**。
   - **记忆化**：生成样本→训练集最近邻距离 vs 真 val 图→训练集最近邻距离
     （统一用 ``pi.eval.diversity.feature_proxy`` 代理特征），比值 <1 提示记忆化。
2. **配置扫描**：8 个完整条件 prompt × CFG∈{1,3,5,7} × steps∈{30,60,100} × 6 种子。
   每组量化：同 prompt 像素两两多样性(L1×255)、Vendi、Recall(vs 真 val,k=3)、
   清晰度（梯度幅值）、条件准确率（object_hue/floor_hue/wall_hue + shape）。
3. 产出 ``runs/diag_quality/diag.json`` + ``report.png``（多面板）+ 少量样例图。

特征说明（重要，诚实边界）
--------------------------
Recall / Vendi 用 ``pi.eval.diversity.feature_proxy``：**8×8 平均池化 RGB +
梯度幅值/方向直方图**，是一个**可复现的 oracle 特征代理**，不是真 oracle、
也不是 FID 的 Inception 特征。**绝对数不跨数据集比**，只在同特征代理下横向比
不同配置。

用法::

    & $py scripts\\diag_gen_quality.py

    # 小规模冒烟
    & $py scripts\\diag_gen_quality.py --cfg 1 3 --steps 30 60 --seeds 0 1 --n 800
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

from pi.data.shapes3d import (  # noqa: E402
    FACTOR_NAMES,
    FACTOR_SIZES,
    SHAPE_NAMES,
    ShapesConfig,
    ShapesSubset,
    factor_dict,
    render_text,
)
from pi.eval import diversity as DV  # noqa: E402
from pi.eval import metrics as M  # noqa: E402
from pi.utils.common import device, set_seed  # noqa: E402
from scripts.sample import decode, load_models, sample  # noqa: E402

# 8 个完整条件 prompt（覆盖不同颜色 / 形状 / 尺寸 / 朝向）。
# 每个 = (floor, wall, object, scale, shape, orientation)。
PROMPT_CFGS = [
    (5, 8, 0, 4, 0, 7),
    (5, 8, 3, 4, 1, 10),
    (2, 0, 4, 0, 2, 4),
    (3, 1, 6, 7, 3, 12),
    (0, 5, 2, 2, 0, 7),
    (8, 9, 5, 4, 1, 0),
    (4, 2, 9, 6, 2, 14),
    (7, 6, 1, 3, 3, 2),
]


# ==========================================================================
# 通用工具
# ==========================================================================
def _jsonify(obj):
    if isinstance(obj, dict):
        return {str(k): _jsonify(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonify(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return [_jsonify(v) for v in obj.tolist()]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return None if np.isnan(float(obj)) else float(obj)
    if isinstance(obj, float):
        return None if np.isnan(obj) else obj
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


def build_prompt(cfg) -> str:
    return render_text(factor_dict(cfg), 0.0, None)


# ==========================================================================
# 第一步：过拟合检查
# ==========================================================================
@torch.no_grad()
def encode_dataset(tok, ds, dev, batch=64):
    """ShapesSubset → (Z (N,K,20) float32 cpu, labels (N,6) int)."""
    zs, labs = [], []
    dl = torch.utils.data.DataLoader(ds, batch_size=batch, shuffle=False, num_workers=0)
    for x, _ids, _msk, lab in dl:
        mu, sigma, h, _ = tok.encode(x.to(dev))
        zs.append(torch.cat([mu, sigma, h], dim=-1).float().cpu())
        labs.append(lab)
    return torch.cat(zs, 0), torch.cat(labs, 0).numpy()


def encode_texts(vocab, labels, max_len):
    ids, msks = [], []
    for lab in labels:
        t = render_text(factor_dict(lab), 0.0, None)
        i, m = vocab.encode(t, max_len=max_len)
        ids.append(i)
        msks.append(m)
    return torch.tensor(np.asarray(ids, np.int64)), torch.tensor(np.asarray(msks, bool))


@torch.no_grad()
def flow_mse_curve(model, Z1, ids, msk, mu_s, sd_s, t_grid, n_draws, dev,
                   chunk=512, seed=1234):
    """按 train_gen.py 的 flow-matching 定义，在固定 t 网格上算 MSE。

    对每个 t：z0 ~ N(0,1)（抽 n_draws 次），zt=(1-t)z0+t z1，target=z1-z0，
    MSE = mean((v - target)^2)。z1 用 ckpt 的 (mu_s, sd_s) 标准化。
    返回每个 t 的标量 MSE 列表。
    """
    model.eval()
    g = torch.Generator(device=dev).manual_seed(seed)
    Z1n = ((Z1.to(dev) - mu_s) / sd_s).float()
    N, K, D = Z1n.shape
    curve = []
    for tval in t_grid:
        se_sum = 0.0
        cnt = 0
        for _ in range(n_draws):
            for s in range(0, N, chunk):
                z1 = Z1n[s:s + chunk]
                b = z1.shape[0]
                z0 = torch.randn(b, K, D, device=dev, generator=g)
                tt = torch.full((b,), float(tval), device=dev)
                zt = (1 - tt[:, None, None]) * z0 + tt[:, None, None] * z1
                v = model(zt, tt, ids[s:s + chunk].to(dev), msk[s:s + chunk].to(dev))
                se_sum += float(((v.float() - (z1 - z0)) ** 2).sum().item())
                cnt += b * K * D
        curve.append(se_sum / max(cnt, 1))
    return curve


# ==========================================================================
# 第二步：生成配置扫描
# ==========================================================================
@torch.no_grad()
def gen_group(model, vocab, tok, prompts, mu_s, sd_s, dev, cfg_scale, steps, seed):
    """固定 (cfg,steps,seed) 生成一组 prompt 图 → (P,64,64,3) float32。"""
    z = sample(model, vocab, prompts, mu_s, sd_s, dev, steps=steps,
               cfg_scale=cfg_scale, seed=seed)
    imgs = decode(tok, z, 64)                      # (P,3,64,64)
    return imgs.permute(0, 2, 3, 1).float().cpu().numpy()


def nearest_nn_dist(query_feat, ref_feat, chunk=256, scale=255.0):
    """每个 query 到 ref 集的最近邻距离（L1 平均绝对差 ×255，与像素判级同口径）。"""
    out = []
    for s in range(0, len(query_feat), chunk):
        q = query_feat[s:s + chunk]
        d = np.empty((len(q), len(ref_feat)), dtype=np.float64)
        for i in range(len(q)):
            d[i] = np.abs(ref_feat - q[i]).mean(axis=1)
        out.append(d.min(axis=1) * scale)
    return np.concatenate(out)


def cond_acc_group(imgs, true_cfgs, n_seeds, grid, palette):
    """一组生成图（seed-major: P 个 prompt × n_seeds，按 prompt 优先堆叠）的条件准确率。

    imgs 形状 (S*P,64,64,3)：索引 = seed*P + p。
    返回 dict: object/floor/wall_hue 像素取色法准确率 + shape 参考近邻准确率。
    """
    arr = np.asarray(imgs, dtype=np.float32)
    P = len(true_cfgs)
    cols = M.classify_colors(arr, palette=palette, grid=grid,
                             base=tuple(true_cfgs[0][:3]))
    obj_true = np.array([c[2] for c in true_cfgs] * n_seeds)
    flo_true = np.array([c[0] for c in true_cfgs] * n_seeds)
    wal_true = np.array([c[1] for c in true_cfgs] * n_seeds)

    shape_ok = []
    for p in range(P):
        idx = [s * P + p for s in range(n_seeds)]
        sub = arr[idx]
        tc = list(true_cfgs[p])
        res = M.reference_nn_accuracy(sub, tc, "shape",
                                      true_levels=[int(tc[4])] * len(idx),
                                      grid=grid)
        shape_ok.extend([1.0 if pp == int(tc[4]) else 0.0 for pp in res["preds"]])
    return {
        "object_hue": float((cols["object_hue"] == obj_true).mean()),
        "floor_hue": float((cols["floor_hue"] == flo_true).mean()),
        "wall_hue": float((cols["wall_hue"] == wal_true).mean()),
        "shape": float(np.mean(shape_ok)),
        "object_fallback_rate": float(cols["object_fallback"].mean()),
    }


def sweep_metrics(groups, prompt_cfgs, n_seeds, val_feat, grid, palette,
                  vendi_sigma2=None, verbose=True):
    """对每个 (cfg, steps) 组算全部指标。groups: dict[(cfg,steps)] -> (S*P,H,W,C)。

    特征全部用**原始** ``feature_proxy``（不做标准化）：标准化会把近常数维度
    （如恒定天空色）放大到主导距离、把 Recall/NN 距离扭曲。原始特征各维本身
    量纲相近（RGB∈[0,1]、直方图归一化），可直接算距离/核。

    Vendi 的 RBF 带宽用**固定的真实集尺度** ``vendi_sigma2``（真实 val 特征两两
    平方距离中位数），而不是每组自适应的中位数——这样"近重复"的生成组才会
    得到 Vendi≈1，能真实反映绝对多样性（否则中位数启发式会把微小噪声放大成
    "看似多样"）。
    """
    P = len(prompt_cfgs)
    rows = []
    for (cfg, steps), gen in sorted(groups.items()):
        n = gen.shape[0]
        feat = DV.feature_proxy(gen)

        pix_div, vendi_intra, sharp = [], [], []
        for p in range(P):
            idx = [s * P + p for s in range(n_seeds)]
            sub = gen[idx]
            pix_div.append(DV.pairwise_diversity(sub, "l1")["mean"])
            vendi_intra.append(DV.vendi_score(feat[idx], sigma2=vendi_sigma2))
            sharp.append(DV.sharpness(sub)["mean"])

        rp = DV.recall_precision(val_feat, feat, k=3)
        vendi_pool = DV.vendi_score(feat, sigma2=vendi_sigma2)
        sharp_all = DV.sharpness(gen)["mean"]
        cond = cond_acc_group(gen, prompt_cfgs, n_seeds, grid, palette)

        row = {
            "cfg": float(cfg),
            "steps": int(steps),
            "n_images": int(n),
            "n_seeds": int(n_seeds),
            "n_prompts": int(P),
            "pixel_diversity_mean": float(np.mean(pix_div)),
            "pixel_diversity_std": float(np.std(pix_div)),
            "vendi_intra_mean": float(np.mean(vendi_intra)),
            "vendi_intra_std": float(np.std(vendi_intra)),
            "vendi_pooled": float(vendi_pool),
            "sharpness_mean": float(sharp_all),
            "recall": rp["recall"],
            "precision": rp["precision"],
            "recall_k": int(rp["k"]),
            "cond_object_hue": cond["object_hue"],
            "cond_floor_hue": cond["floor_hue"],
            "cond_wall_hue": cond["wall_hue"],
            "cond_shape": cond["shape"],
            "object_fallback_rate": cond["object_fallback_rate"],
        }
        rows.append(row)
        if verbose:
            print(f"  cfg={cfg:>3} steps={steps:>3} | pix={row['pixel_diversity_mean']:6.2f} "
                  f"vendi={row['vendi_intra_mean']:4.2f} recall={row['recall']:.3f} "
                  f"sharp={row['sharpness_mean']:5.2f} objHue={row['cond_object_hue']:.2f} "
                  f"shape={row['cond_shape']:.2f}")
    return rows


# ==========================================================================
# 报告图
# ==========================================================================
def make_report(diag, out_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # 中文字体（Windows）：避免中文变成方块
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    rows = diag["sweep"]["rows"]
    cfgs = diag["sweep"]["cfgs"]
    steps_list = diag["sweep"]["steps"]
    colors = {s: c for s, c in zip(steps_list, ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"])}

    def series(key, steps):
        d = {r["cfg"]: r[key] for r in rows if r["steps"] == steps}
        return [d.get(c, np.nan) for c in cfgs]

    fig, axes = plt.subplots(2, 3, figsize=(16.5, 9.2))
    fig.suptitle("gen_3000_full 生成质量 / 多样性诊断（不改架构，只扫 CFG / 步数 / 种子）",
                 fontsize=14, fontweight="bold")

    # 1) 过拟合 MSE vs t
    ax = axes[0, 0]
    of = diag["overfit"]
    if of and "t_grid" in of:
        ax.plot(of["t_grid"], of["train_mse"], "o-", label="train (2940)", color="#1f77b4")
        ax.plot(of["t_grid"], of["val_mse"], "s--", label="val (60)", color="#d62728")
        ax.set_title(f"① 过拟合检查：train/val MSE（gap_mean={of['gap_mean']:.4f}）")
        ax.legend(fontsize=8)
    else:
        ax.set_title("① 过拟合检查（已跳过）")
    ax.set_xlabel("flow-matching 时间 t")
    ax.set_ylabel("MSE（标准化 z 空间）")
    ax.grid(alpha=0.3)
    mem = diag["memorization"]["groups"]
    if mem:
        first = list(mem.items())[0][1]
        ax.text(0.02, 0.02,
                f"记忆化 ratio_rgb gen/val NN≈{first['ratio_rgb']:.2f}\n(<1 提示偏记忆)",
                transform=ax.transAxes, fontsize=8, va="bottom",
                bbox=dict(boxstyle="round", fc="#fff3cd", alpha=0.8))

    # 2) 像素两两多样性
    ax = axes[0, 1]
    for s in steps_list:
        ax.plot(cfgs, series("pixel_diversity_mean", s), "o-", color=colors[s], label=f"steps={s}")
    ref_pd = diag["sweep"].get("pixel_diversity_real_val_reference")
    if ref_pd:
        ax.axhline(ref_pd, color="gray", ls=":", lw=1.2, label=f"真 val={ref_pd:.0f}")
    ax.set_xlabel("CFG scale")
    ax.set_ylabel("同 prompt 像素 L1 ×255")
    ax.set_title("② 多样性：同 prompt 换种子的像素两两差（越大越多样）")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    # 3) Vendi（概念内）
    ax = axes[0, 2]
    for s in steps_list:
        ax.plot(cfgs, series("vendi_intra_mean", s), "o-", color=colors[s], label=f"steps={s}")
    ref = diag["sweep"].get("vendi_real_val_reference")
    if ref:
        ax.axhline(ref, color="gray", ls=":", lw=1.2, label=f"真 val 参考={ref:.1f}")
    ax.set_xlabel("CFG scale")
    ax.set_ylabel("Vendi（每 prompt 6 种子，均值）")
    ax.set_title("③ Vendi（概念内有效模式数；代理特征）")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)

    # 4) Recall
    ax = axes[1, 0]
    for s in steps_list:
        ax.plot(cfgs, series("recall", s), "o-", color=colors[s], label=f"steps={s}")
    ax.set_xlabel("CFG scale")
    ax.set_ylabel("Recall vs 真 val（k=3）")
    ax.set_title("④ Recall（对真 val 流形的覆盖；越高越不漏模式）")
    ax.set_ylim(-0.02, 1.02)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    # 5) 清晰度
    ax = axes[1, 1]
    for s in steps_list:
        ax.plot(cfgs, series("sharpness_mean", s), "o-", color=colors[s], label=f"steps={s}")
    ref_sh = diag["sweep"].get("sharpness_real_val_reference")
    if ref_sh:
        ax.axhline(ref_sh, color="gray", ls=":", lw=1.2, label=f"真 val={ref_sh:.2f}")
    ax.set_xlabel("CFG scale")
    ax.set_ylabel("平均梯度幅值 ×255")
    ax.set_title("⑤ 清晰度（越大越不糊）")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)

    # 6) 条件准确率：object_hue（实线）/ shape（虚线）
    ax = axes[1, 2]
    for s in steps_list:
        ax.plot(cfgs, series("cond_object_hue", s), "o-", color=colors[s],
                label=f"objHue steps={s}")
        ax.plot(cfgs, series("cond_shape", s), "x--", color=colors[s], alpha=0.8,
                label=f"shape steps={s}")
    ax.set_xlabel("CFG scale")
    ax.set_ylabel("条件准确率")
    ax.set_title("⑥ 条件准确率（实线=物体色 / 虚线=形状）")
    ax.set_ylim(-0.02, 1.02)
    ax.legend(fontsize=6, ncol=2)
    ax.grid(alpha=0.3)

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=140)
    plt.close(fig)
    print("saved", out_path)


def save_sample_grid(groups, prompt_cfgs, n_seeds, out_path, cfg=3.0, step=60):
    """一张 prompt 在 4 个 CFG × 3 个 steps 下的样例图（每个格子取该 prompt 的第 0 个种子）。"""
    from PIL import Image
    cfgs = [1.0, 3.0, 5.0, 7.0]
    steps = [30, 60, 100]
    cell = 64
    pad = 4
    P = len(prompt_cfgs)
    canvas = Image.new("RGB", (len(steps) * (cell + pad) + 120, len(cfgs) * (cell + pad) + 24),
                       (255, 255, 255))
    from PIL import ImageDraw
    draw = ImageDraw.Draw(canvas)
    draw.text((2, 2), "prompt#0  (row=CFG, col=steps, seed=0)", fill=(0, 0, 0))
    for ri, c in enumerate(cfgs):
        draw.text((2, 24 + ri * (cell + pad) + 24), f"cfg{c:g}", fill=(0, 0, 0))
        for ci, s in enumerate(steps):
            key = (c, s)
            if key not in groups:
                continue
            gen = groups[key]
            img = np.clip(gen[0], 0, 1)          # seed0, prompt0
            pil = Image.fromarray((img * 255).astype(np.uint8))
            canvas.paste(pil, (120 + ci * (cell + pad), 24 + ri * (cell + pad)))
    canvas.save(out_path)
    print("saved", out_path)


# ==========================================================================
# main
# ==========================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, default=r"D:\Pi\runs\gen_3000_full\gen.pt")
    ap.add_argument("--tokenizer", type=str, default=r"D:\Pi\runs\tokenizer_3000\tokenizer.pt")
    ap.add_argument("--outdir", type=str, default=r"D:\Pi\runs\diag_quality")
    ap.add_argument("--n", type=int, default=3000, help="数据集池大小（须与 ckpt 训练时一致）")
    ap.add_argument("--seed", type=int, default=0, help="数据集池种子 + 全局种子")
    ap.add_argument("--cfg", nargs="+", type=float, default=[1.0, 3.0, 5.0, 7.0])
    ap.add_argument("--steps", nargs="+", type=int, default=[30, 60, 100])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4, 5])
    ap.add_argument("--h5", type=str, default=M.DEFAULT_H5)
    ap.add_argument("--skip-overfit", action="store_true")
    ap.add_argument("--overfit-t", nargs="+", type=float,
                    default=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
    ap.add_argument("--overfit-draws", type=int, default=4)
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    set_seed(args.seed)
    dev = device()
    print(f"device = {dev}")
    t0 = time.time()

    tok, model, vocab, mu_s, sd_s, dcfg = load_models(args.ckpt, args.tokenizer, dev)
    grid = M.RefGrid(args.h5)
    palette = M.build_hue_palette(grid, base=(0, 3, 6))
    prompt_texts = [build_prompt(c) for c in PROMPT_CFGS]
    print(f"prompts = {len(prompt_texts)}  cfgs={args.cfg}  steps={args.steps}  seeds={args.seeds}")

    # 数据集池（train/val 不相交；与 ckpt 训练时 --n/--seed 一致）
    cfg_ds = ShapesConfig(subset_size=args.n, seed=args.seed)
    ds_tr = ShapesSubset(cfg_ds, train=True, split="train")
    ds_va = ShapesSubset(cfg_ds, train=False, split="val")
    print(f"  dataset pool: train={len(ds_tr)} val={len(ds_va)}")

    # ---------- 1) 过拟合 ----------
    overfit = {}
    if not args.skip_overfit:
        print("\n[1/3] 过拟合检查：编码 train/val 并用 tokenizer 潜变量算 flow-matching MSE ...")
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
            "text_protocol": "统一完整文本 render_text(omit_prob=0)",
            "n_z0_draws": int(args.overfit_draws),
            "z_dim": "K=32, prim_dim=20",
        }
        print(f"  train_mse_mean={overfit['train_mse_mean']:.4f} "
              f"val_mse_mean={overfit['val_mse_mean']:.4f} gap_mean={overfit['gap_mean']:.4f} "
              f"(rel {overfit['gap_rel']*100:.1f}%)")

    # ---------- 2) 生成扫描 ----------
    print(f"\n[2/3] 配置扫描：{len(args.cfg)}×{len(args.steps)} 组 × {len(args.seeds)} 种子 ...")
    groups = {}
    for cfg in args.cfg:
        for st in args.steps:
            per_seed = []
            for sd in args.seeds:
                per_seed.append(gen_group(model, vocab, tok, prompt_texts, mu_s, sd_s,
                                          dev, cfg, st, sd))
            groups[(cfg, st)] = np.concatenate(per_seed, axis=0)  # seed-major (S*P,...)

    # 特征（原始，不做标准化）：真实集特征用于 Recall / 最近邻
    raw_tr = DV.feature_proxy(ds_tr.imgs.astype(np.float32) / 255.0)
    raw_va = DV.feature_proxy(ds_va.imgs.astype(np.float32) / 255.0)
    train_feat = raw_tr
    val_feat = raw_va
    n_rgb = 8 * 8 * 3
    # Vendi 的固定 RBF 带宽：真实 val 特征两两平方距离中位数（绝对尺度基准）
    vsq = DV._sqdist(raw_va, raw_va)
    off = vsq[~np.eye(len(raw_va), dtype=bool)]
    vendi_sigma2 = float(np.median(off[off > 1e-12])) if off.size else 1.0
    # 真实 val 的参考值（画在图里作基准线）
    val_imgs_f = ds_va.imgs.astype(np.float32) / 255.0
    sharp_real_val = float(DV.sharpness(val_imgs_f)["mean"])
    pixdiv_real_val = float(DV.pairwise_diversity(val_imgs_f, "l1")["mean"])
    print(f"  real features: train {train_feat.shape}, val {val_feat.shape}, "
          f"vendi_sigma2={vendi_sigma2:.4f}, 真val sharp={sharp_real_val:.2f}, "
          f"真val 两两多样性={pixdiv_real_val:.2f}")

    rows = sweep_metrics(groups, PROMPT_CFGS, len(args.seeds), val_feat,
                         grid, palette, vendi_sigma2=vendi_sigma2)

    # ---------- 记忆化 ----------
    print("\n[3/3] 记忆化：生成图 / 真 val 图 到训练集的最近邻距离（统一代理特征）...")
    mem_groups = {}
    rgb_train = raw_tr[:, :n_rgb]
    rgb_val = raw_va[:, :n_rgb]
    rgb_val_nn = nearest_nn_dist(rgb_val, rgb_train)
    for cfg in [c for c in [1.0, 3.0, 7.0] if c in args.cfg]:
        st = 60 if 60 in args.steps else args.steps[0]
        gen = groups.get((cfg, st))
        if gen is None:
            continue
        raw_g = DV.feature_proxy(gen)
        gen_nn = nearest_nn_dist(raw_g, train_feat)
        val_nn = nearest_nn_dist(val_feat, train_feat)
        rgb_gen_nn = nearest_nn_dist(raw_g[:, :n_rgb], rgb_train)
        mem_groups[f"cfg{cfg:g}_steps{st}"] = {
            "gen_nn_mean": float(gen_nn.mean()),
            "gen_nn_median": float(np.median(gen_nn)),
            "val_nn_mean": float(val_nn.mean()),
            "val_nn_median": float(np.median(val_nn)),
            "ratio_proxy": float(gen_nn.mean() / max(val_nn.mean(), 1e-9)),
            "rgb_gen_nn_mean": float(rgb_gen_nn.mean()),
            "rgb_val_nn_mean": float(rgb_val_nn.mean()),
            "ratio_rgb": float(rgb_gen_nn.mean() / max(rgb_val_nn.mean(), 1e-9)),
            "note": "ratio<1 => 生成样本比真 val 更靠近训练集 => 提示记忆化；"
                    "ratio_proxy 对模糊敏感，ratio_rgb（仅池化RGB）更稳健",
        }
        print(f"  {cfg}/{st}: gen_nn={gen_nn.mean():.4f} val_nn={val_nn.mean():.4f} "
              f"ratio_proxy={gen_nn.mean()/max(val_nn.mean(),1e-9):.3f} | "
              f"rgb ratio={rgb_gen_nn.mean()/max(rgb_val_nn.mean(),1e-9):.3f}")

    # ---------- 汇总 ----------
    diag = {
        "meta": {
            "ckpt": args.ckpt,
            "tokenizer": args.tokenizer,
            "device": str(dev),
            "n_pool": int(args.n),
            "seed": int(args.seed),
            "prompt_cfgs": [list(c) for c in PROMPT_CFGS],
            "prompt_texts": prompt_texts,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "elapsed_sec": round(time.time() - t0, 1),
            "feature_proxy": "8x8 avgpool RGB + grad mag(16) + grad ori(8) hist; "
                             "ORACLE 代理特征，绝对数不跨数据集比",
            "recall_definition": "Kynkäänniemi k=3, 生成 vs 真 val(60)",
            "vendi_definition": "exp(归一化特征值熵), 每 prompt 6 种子再平均; "
                                "RBF 带宽固定为真实 val 特征两两平方距离中位数",
        },
        "overfit": overfit,
        "memorization": {
            "feature": "pi.eval.diversity.feature_proxy（代理）",
            "groups": mem_groups,
        },
        "sweep": {
            "cfgs": [float(c) for c in args.cfg],
            "steps": [int(s) for s in args.steps],
            "seeds": [int(s) for s in args.seeds],
            "vendi_sigma2": float(vendi_sigma2),
            "vendi_real_val_reference": float(DV.vendi_score(raw_va, sigma2=vendi_sigma2)),
            "sharpness_real_val_reference": sharp_real_val,
            "pixel_diversity_real_val_reference": pixdiv_real_val,
            "rows": rows,
        },
    }
    out_json = os.path.join(args.outdir, "diag.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(_jsonify(diag), f, ensure_ascii=False, indent=2)
    print("saved", out_json)

    make_report(diag, os.path.join(args.outdir, "report.png"))
    save_sample_grid(groups, PROMPT_CFGS, len(args.seeds),
                     os.path.join(args.outdir, "samples_cfg_steps.png"))
    grid.close()
    print(f"\nDONE in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
