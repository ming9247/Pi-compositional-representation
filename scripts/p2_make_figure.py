"""B2 T-Patch 结果图：G2 对照 + AE 天花板检查 -> runs/p2/b2_report.png"""
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def main():
    comp = json.load(open(r"D:\Pi\runs\p2\b2_compare.json", encoding="utf-8"))
    ae = json.load(open(r"D:\Pi\runs\p2\b2_ae_check.json", encoding="utf-8"))

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))
    fig.suptitle("P2 · B2（T-Patch 卷积 AE 基线）vs π（B0）", fontsize=14, fontweight="bold")

    # Panel A: G2 per-seed
    ax = axes[0]
    pi_g2 = comp["pi_B0"]["G2_per_run"]
    b2_g2 = comp["B2_tpatch"]["G2_per_run"]
    groups = ["π B0\n(2 seeds)", "B2 T-Patch\n(3 seeds)"]
    data = [pi_g2, b2_g2]
    bp = ax.boxplot(data, tick_labels=groups, widths=0.45, showmeans=True)
    for i, vals in enumerate(data):
        x = np.random.default_rng(0).normal(i + 1, 0.04, len(vals))
        ax.scatter(x, vals, color=["#1f77b4", "#ff7f0e"][i], zorder=3, s=40)
    ax.plot([1, 2], [comp["pi_B0"]["G2_mean"], comp["B2_tpatch"]["G2_mean"]],
            "k--", lw=1, alpha=0.6)
    ax.axhline(0.10, color="green", ls=":", lw=1, label="G2 下窗 0.10")
    ax.axhline(0.50, color="green", ls=":", lw=1, label="G2 上窗 0.50")
    ax.set_ylabel("G2 both (反规范留出)")
    ax.set_title(f"G2: π={comp['pi_B0']['G2_mean']:.3f} vs B2={comp['B2_tpatch']['G2_mean']:.3f} "
                 f"(Δ={comp['delta_B2_minus_pi_G2']:+.3f})")
    ax.legend(fontsize=8); ax.grid(alpha=0.25, axis="y")

    # Panel B: AE 天花板检查
    ax = axes[1]
    labels = ["AE roundtrip\n(real heldout)", "B2 生成\n(decoder-only)"]
    vals = [ae["ae_roundtrip_real"]["counter_shape"], ae["b2_gen_decoder_only"]["counter_shape"]]
    bars = ax.bar(labels, vals, color=["#2ca02c", "#d62728"], alpha=0.85)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.3f}", ha="center")
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("counter 物体 shape 准确率")
    ax.set_title("B2 AE 解码器可渲染 counter（roundtrip 0.95）\n→ 低 G2 是生成器侧绑定失败，非解码器天花板")
    ax.grid(alpha=0.25, axis="y")

    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out = r"D:\Pi\runs\p2\b2_report.png"
    fig.savefig(out, dpi=140); plt.close(fig)
    print("saved", out)


if __name__ == "__main__":
    main()
