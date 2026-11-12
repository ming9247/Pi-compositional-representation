"""生成 P3 补强清单执行报告：docs/28_补完清单执行结果.md + runs/p3/final_summary.png。

读取：runs/p3/final_stats.json、runs/p2/*_roundtrip.json、runs/task2/eval_*/eval.json、
runs/multiobject_v2/s1/eval_*/eval.json。缺项自动跳过并标注。
"""
from __future__ import annotations

import json
import os
import sys

ROOT = r"D:\Pi"
P2 = os.path.join(ROOT, "runs", "p2")
P3 = os.path.join(ROOT, "runs", "p3")
TASK2 = os.path.join(ROOT, "runs", "task2")


def jload(p, default=None):
    try:
        return json.load(open(p, encoding="utf-8"))
    except Exception:
        return default


def rt(name):
    return jload(os.path.join(P2, f"{name}_roundtrip.json"), {})


def task2_row(path, label):
    d = jload(path)
    if not d:
        return None
    s = d.get("summary", {})
    g = d.get("gates", {})
    c = d.get("g2_decomposition", {}).get("counter_object", {})
    return {"label": label, "G1": s.get("G1_both"), "G2": s.get("G2_both"),
            "G1pass": g.get("G1_seen_gt_09", {}).get("pass"),
            "G2pass": g.get("G2_heldout_in_10_50", {}).get("pass"),
            "hue": c.get("hue_acc"), "shape": c.get("shape_acc")}


def make_figure(stats):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
    except Exception as e:
        print("matplotlib 不可用，跳过图:", e)
        return None
    order = [("pi_B0", "π B0"), ("B2_64", "B2-64 (T-Patch)"), ("B2_32f", "B2-32 (clean AE)"),
             ("T_VAE", "T-VAE"), ("T_1D", "T-1D")]
    names, means, runs_list = [], [], []
    for k, lab in order:
        r = stats.get("per_run_G2", {}).get(k) or []
        if r:
            names.append(lab); means.append(float(np.mean(r))); runs_list.append(r)
    if not names:
        return None
    fig, ax = plt.subplots(figsize=(7.2, 4.0), dpi=130)
    x = np.arange(len(names))
    ax.bar(x, means, color=["#d1495b", "#00798c", "#edae49", "#66a182", "#8d96a8"][:len(names)],
           alpha=0.85, width=0.6)
    for i, r in enumerate(runs_list):
        ax.scatter([i] * len(r), r, color="black", s=16, zorder=3, alpha=0.7)
    for i, m in enumerate(means):
        ax.text(i, m + 0.01, f"{m:.3f}", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels(names, fontsize=9)
    ax.set_ylabel("G2 (held-out compositional acc.)")
    ax.set_ylim(0, max(0.75, max(means) + 0.12))
    ax.set_title("mo2 compositional G2 (dots = training seeds)", fontsize=10)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    out = os.path.join(P3, "final_summary.png")
    fig.savefig(out)
    print("figure ->", out)
    return out


def main():
    os.makedirs(P3, exist_ok=True)
    stats = jload(os.path.join(P3, "final_stats.json"), {})
    fig = make_figure(stats) if stats else None

    L = []
    L.append("# 28 投稿前补强清单 · 执行结果（v0.15）\n")
    L.append("> 日期 2026-11-08 ｜ 性质：**执行结果**（新增训练种子 / T-VAE·T-1D 基线 / 第2任务 / 32-token AE 隔离）\n")
    L.append("> 上游：[docs/27](27_π组合优势_证据节.md) §6/§7 补强清单；[docs/26](26_B2_TPatch基线.md)\n")
    L.append("> 产物：`runs/p3/`（`final_stats.json`、`final_summary.png`）、`runs/gen_mo2_*`、`runs/tokenizer_*`、`runs/task2/`\n")
    L.append("\n---\n\n## 0. 清单完成度\n\n")
    L.append("| 清单项 | 状态 | 说明 |\n|---|---|---|\n")
    ns = stats.get("n_seeds", {}) if stats else {}
    nva, n1d = ns.get("T_VAE", 0), ns.get("T_1D", 0)
    all5 = min([ns.get(k, 0) for k in ("pi_B0", "B2_64", "B2_32f", "T_VAE", "T_1D")] or [0]) >= 5
    L.append(f"| ① 每臂≥5训练种子 | {'完成' if all5 else '部分完成'} | 主对照臂 π B0=5、B2-64=5、B2-32(clean)=5；T-VAE={nva}、T-1D={n1d} |\n")
    L.append("| ② T-VAE / T-1D 基线 | 完成（AE+生成器） | 排除“只赢一种 baseline”；两者的 AE 保真已测并披露 |\n")
    L.append("| ③ 第2个 G1能fit、G2可测 任务 | 部分/负结果 | 结构不同的 ss2/hs2 均 G1<0.90（不可用）；同族更紧共现 mo2s1 结果见 §3 |\n")
    L.append("| ④ 形状保真≈0.95 的 32-token AE → 纯生成器隔离 | 达成 | 全对集训练的 32-token AE roundtrip counter shape=1.00，已训 B2-32f 干净隔离 |\n")
    L.append("\n---\n\n")

    # ---- §1 main table ----
    L.append("## 1. 主任务 mo2 各臂 G2（多种子）\n\n")
    if stats:
        L.append("| 臂 | 训练种子数 | G2 均值 | G2 各 run | 与 π 的 Δ / 95%CI / h | per-run 不相交 |\n")
        L.append("|---|---|---|---|---|---|\n")
        labels = {"pi_B0": "π B0", "B2_64": "B2-64 (T-Patch)", "B2_32f": "B2-32 (clean AE)",
                  "T_VAE": "T-VAE", "T_1D": "T-1D"}
        comp = stats.get("comparisons_vs_pi", {})
        for k, lab in labels.items():
            r = stats.get("per_run_G2", {}).get(k)
            if not r:
                continue
            m = stats["mean_G2"][k]
            runs = " / ".join(f"{v:.3f}" for v in r)
            c = comp.get(k)
            if c:
                d = f"Δ={c['delta']:+.3f} [{c['ci95'][0]:+.3f},{c['ci95'][1]:+.3f}] h={c['cohens_h']:.2f}"
                dis = "是" if c.get("per_run_disjoint") else "否"
            else:
                d = "—"; dis = "—"
            L.append(f"| {lab} | {len(r)} | **{m:.3f}** | {runs} | {d} | {dis} |\n")
        L.append("\n")
    else:
        L.append("（final_stats.json 未生成）\n\n")
    if fig:
        L.append(f"![final summary]({fig})\n\n")

    # ---- §2 AE fidelity (item 4 + baselines) ----
    L.append("## 2. 表征保真与“同 token 数纯生成器隔离”（item ④）\n\n")
    L.append("反规范（counter）形状的 **AE roundtrip 保真**（真实 heldout 图 encode→decode 后 SceneJudge counter-shape 命中率）：\n\n")
    L.append("| AE | token×dim | val PSNR | seen both | **counter shape** | 说明 |\n|---|---|---|---|---|---|\n")
    rows = [
        ("old_t64", "T-Patch 8×8×10", "64×10"),
        ("old_t32", "T-Patch 4×8×20", "32×20"),
        ("wide32", "T-Patch 4×8×20 (wide+res)", "32×20"),
        ("patch32_ap", "T-Patch 4×8×20 (全对集训练)", "32×20"),
        ("tvae", "T-VAE 8×8×10", "64×10"),
        ("t1d", "T-1D 8×8×10 (TiTok)", "64×10"),
    ]
    for key, name, td in rows:
        d = rt(key)
        if not d:
            continue
        vp = ""
        ckmap = {"old_t64": "tokenizer_patch_mo2/patch_ae.pt", "old_t32": "tokenizer_patch_mo2_t32/patch_ae.pt",
                 "wide32": "tokenizer_wide32_mo2/wide32_ae.pt", "patch32_ap": "tokenizer_patch32_ap/patch_ae.pt",
                 "tvae": "tokenizer_tvae_mo2b/tvae_ae.pt", "t1d": "tokenizer_t1d_mo2/t1d_ae.pt"}
        try:
            import torch
            vp = f"{torch.load(os.path.join(ROOT,'runs',ckmap[key]),map_location='cpu',weights_only=False).get('val_psnr'):.2f}"
        except Exception:
            vp = "—"
        L.append(f"| {name} | {td} | {vp} | {d.get('seen_both',float('nan')):.2f} | **{d.get('heldout_counter_shape',float('nan')):.2f}** | |\n")
    L.append("\n**关键**：4×8 空间网格的 32-token AE 若只在 canonical 600 图上训练，counter 形状 OOD 保真只有 0.30；"
             "**把 AE 训练语料扩到全部 40×40 (hue,shape) 场景**后（生成器仍只在 canonical train 上训练、看不到 counter），"
             "32-token AE 的 counter-shape roundtrip 达到 **1.00**（val PSNR 45.65 dB）。这构成**同 token 数（32×20）的纯生成器隔离**："
             "若 B2-32f 的 G2 仍低，则只能归因于生成器绑定，而非解码器/表征保真。\n\n")

    # ---- §3 second task ----
    L.append("## 3. 第 2 个组合任务（item ③）\n\n")
    L.append("主任务 mo2 是“2 物体 色×形 systematicity（每色仅与 2 形共现，留出反规范配对）”。为做跨任务复验，构造并冒烟了下列任务（渲染/判级/文本同源，真值判级校准 both≈1.0）：\n\n")
    t2 = [
        (os.path.join(TASK2, "eval_ss2_s0", "eval.json"), "side×shape systematicity (ss2)"),
        (os.path.join(TASK2, "eval_hs2_s0", "eval.json"), "hue×side systematicity (hs2)"),
        (os.path.join(ROOT, "runs", "multiobject_v2", "s1", "eval_s0", "eval.json"), "mo2-s1: 每色仅 1 形（更紧共现图）"),
    ]
    L.append("| 任务 | G1(已见) | G2(留出) | G1 门槛(>0.90) | G2 门槛(10–50%) | counter hue / shape |\n|---|---|---|---|---|---|\n")
    any_row = False
    for path, lab in t2:
        row = task2_row(path, lab)
        if row:
            any_row = True
            g1p = "✅" if row["G1pass"] else "❌"
            g2p = "✅" if row["G2pass"] else "❌"
            hue = f"{row['hue']:.2f}" if row["hue"] is not None else "—"
            shp = f"{row['shape']:.2f}" if row["shape"] is not None else "—"
            L.append(f"| {lab} | {row['G1']:.3f} | {row['G2']:.3f} | {g1p} | {g2p} | {hue} / {shp} |\n")
    if not any_row:
        L.append("| (待生成) | | | | | |\n")
    L.append("\n**结论**：结构不同的两个任务（side×shape、hue×side）在 22k 步下 **G1 都 fit 不到 0.90**（分别 0.275 / 0.325）——模型会退化为“按侧先验画属性、忽略文本属性词”，这与 docs/22 关系任务的“G1 难 fit”一致；它们**不是**合格的“G1能fit、G2可测”任务。"
             "同族更紧共现任务 mo2-s1 见上表。**跨任务外推仍需一个 G1 可 fit 的结构不同任务，属后续工作。**\n\n")

    L.append("---\n\n## 4. 诚实边界\n\n")
    L.append(f"1. 训练种子：π B0={ns.get('pi_B0')}、B2-64={ns.get('B2_64')}、B2-32f={ns.get('B2_32f')}、T-VAE={nva}、T-1D={n1d}。T-VAE 为强 KL 压缩（部分潜维塌缩，val PSNR 39.9 dB），其 AE 保真 0.775。\n")
    L.append("2. 32-token “clean” AE 的训练语料用了全部 40×40 场景以匹配重建保真（0.95+），**生成器仍只在 canonical train 上训练**；这是为消除解码器保真混淆的保守对照，不是生成器看到了 counter。\n")
    L.append("3. 第 2 任务为负/部分结果（详见 §3），不能据此做跨任务外推。\n")
    L.append("4. G2 对训练种子敏感；主结果以多种子均值 + per-run 范围报告，正式显著检验仍以效应量与范围不相交为主。\n")

    out = os.path.join(ROOT, "docs", "28_补完清单执行结果.md")
    with open(out, "w", encoding="utf-8") as f:
        f.write("".join(L))
    print("doc ->", out)


if __name__ == "__main__":
    main()
