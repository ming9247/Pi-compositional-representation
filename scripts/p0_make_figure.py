"""P0 汇总图：A0 / A1a / A1b / R1' 四联图 -> runs/p0/P0_report.png"""
from __future__ import annotations

import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
ROOT = r"D:\Pi\runs\p0"


def load(p):
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


def main():
    a0 = load(os.path.join(ROOT, "a0_roundtrip.json"))
    a0e = load(os.path.join(ROOT, "a0_encoder_attribution.json"))
    r1 = load(os.path.join(ROOT, "r1_diversity.json"))
    a1a = load(os.path.join(ROOT, "a1a_cfg", "summary.json"))
    a1b = load(os.path.join(ROOT, "a1b_compose", "summary.json"))

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.2))
    fig.suptitle("P0 归因包结果总览（零训练，复用已训权重）", fontsize=15, fontweight="bold")

    # ---- A0 ----
    ax = axes[0, 0]
    labels = ["seen\nroundtrip", "heldout\nroundtrip", "decoder-only\n(gen) counter-shape",
              "encode->decode\ncounter-shape"]
    vals = [a0["test_seen_roundtrip"]["both"], a0["heldout_ceiling_both"],
            a0e["b0_generated_decoder_only"]["counter_shape"],
            a0e["real_heldout_enc_dec"]["counter_shape"]]
    colors = ["#2ca02c", "#d62728", "#1f77b4", "#d62728"]
    bars = ax.bar(labels, vals, color=colors, alpha=0.85)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.3f}", ha="center", fontsize=9)
    ax.axhline(0.90, color="green", ls="--", lw=1, label="clean 0.90")
    ax.axhline(0.75, color="orange", ls=":", lw=1, label="severe 0.75")
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("accuracy / counter shape acc")
    ax.set_title("A0 tokenizer 天花板\n(roundtrip 字面 severe，但解码器可渲染 counter 形状→编码器归因)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25, axis="y")

    # ---- A1a ----
    ax = axes[0, 1]
    cfgs = [float(c) for c in a1a["cfgs"]]
    rows = a1a["rows"]
    arms = list(a1a["arms"].keys())
    # B0 mean
    b0_vals = []
    for cfg in cfgs:
        v = [r["G2_both"] for r in rows if r["arm"].startswith("B0") and r["cfg"] == cfg]
        b0_vals.append(np.mean(v))
    ax.plot(cfgs, b0_vals, "o-", color="black", lw=2.5, label="B0 (mean)")
    for arm in arms:
        if arm.startswith("B0"):
            continue
        vals = [next(r["G2_both"] for r in rows if r["arm"] == arm and r["cfg"] == cfg) for cfg in cfgs]
        ax.plot(cfgs, vals, "o--", alpha=0.8, label=arm)
    ax.axvspan(4.0, 7.6, color="red", alpha=0.08)
    ax.text(5.6, 0.02, "cfg>=5 越界\n不作改进证据", ha="center", fontsize=8, color="darkred")
    ax.set_xlabel("cfg scale"); ax.set_ylabel("G2 both")
    ax.set_title("A1a 各臂 cfg 扫描（完整联合 prompt）")
    ax.legend(fontsize=7); ax.grid(alpha=0.25)

    # ---- A1b ----
    ax = axes[1, 0]
    b = a1b["arms"]
    names = list(b.keys())
    g2c = [b[n]["G2_compose_both"] for n in names]
    cols = ["#1f77b4" if b[n]["kind"] == "B0" else "#ff7f0e" for n in names]
    bars = ax.bar(range(len(names)), g2c, color=cols, alpha=0.85)
    for i, v in enumerate(g2c):
        ax.text(i, v + 0.01, f"{v:.3f}", ha="center", fontsize=8)
    ax.axhline(a1b["b0_best"]["G2_both"], color="black", ls="--", lw=1.5,
               label=f"B0 最优单 prompt G2={a1b['b0_best']['G2_both']:.3f}")
    ax.axhline(a1b["b0_best"]["G2_both"] + 0.10, color="red", ls=":", lw=1,
               label="达标线 = B0+0.10")
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=35, ha="right", fontsize=8)
    ax.set_ylabel("G2_comp (求交推理)")
    ax.set_title("A1b 分因子求交推理（蓝=B0控制 / 橙=partial）")
    ax.legend(fontsize=8); ax.grid(alpha=0.25, axis="y")

    # ---- R1' ----
    ax = axes[1, 1]
    pm = r1["arms"]["gen_3000_partial"]
    vals = [pm["pix_div_full_prompt"], pm["pix_div_partial_prompt"]]
    ax.bar(["全条件 prompt", "部分条件 prompt"], vals, color=["#8c564b", "#17becf"], alpha=0.85)
    ax.set_yscale("log")
    for i, v in enumerate(vals):
        ax.text(i, v * 1.15, f"{v:.2f}", ha="center", fontsize=10)
    ax.set_ylabel("同 prompt 像素两两多样性 (log)")
    ratio = r1["criteria"]["pix_div_ratio"]
    ax.set_title(f"R1' 多样性协议重算：partial/full = {ratio:.1f}× (>=50× -> 撤回坍塌)")
    ax.text(0.5, 0.5, f"生成/重建 清晰度比 = {r1['sharpness_threeway']['gen_over_recon']:.3f}\n"
                      f"(<0.95 -> 糊非仅 tokenizer)",
            transform=ax.transAxes, fontsize=10, ha="center",
            bbox=dict(boxstyle="round", fc="#fff3cd", alpha=0.9))

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out = os.path.join(ROOT, "P0_report.png")
    fig.savefig(out, dpi=140)
    plt.close(fig)
    print("saved", out)


if __name__ == "__main__":
    main()
