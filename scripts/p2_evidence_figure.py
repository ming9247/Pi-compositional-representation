"""证据节锚图：(A) G2 三方对照；(B) 重建保真 vs 组合生成 的解耦。
-> runs/p2/evidence_figure.png
"""
import json

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def main():
    st = json.load(open(r"D:\Pi\runs\p2\advantage_stats.json", encoding="utf-8"))
    a0 = json.load(open(r"D:\Pi\runs\p0\a0_roundtrip.json", encoding="utf-8"))
    pi_rt = a0["heldout_counter_object_decomp"]["shape_acc"]      # π tokenizer encoder roundtrip
    ae = st.get("ae_roundtrip_counter_shape", {})
    arms = ["π B0", "B2-64\n(64tok)", "B2-32\n(32tok)"]
    g2 = [st["mean_G2"]["pi_B0"], st["mean_G2"]["B2_64"], st["mean_G2"]["B2_32"]]
    runs = [st["per_run_G2"]["pi_B0"], st["per_run_G2"]["B2_64"], st["per_run_G2"]["B2_32"]]
    rt = [pi_rt, ae.get("B2_64"), ae.get("B2_32")]
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c"]

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.6))
    fig.suptitle("π 组合优势证据：同生成器/数据/超参，仅换表征", fontsize=14, fontweight="bold")

    # A: G2
    ax = axes[0]
    bars = ax.bar(arms, g2, color=colors, alpha=0.85, width=0.6)
    for i, (b, m, rs) in enumerate(zip(bars, g2, runs)):
        ax.text(i, m + 0.015, f"{m:.3f}", ha="center", fontsize=10, fontweight="bold")
        x = np.random.default_rng(i).normal(i, 0.05, len(rs))
        ax.scatter(x, rs, s=45, zorder=3, color="black")
    b64 = st["bootstrap_pi_minus_B2_64_pooled"]
    ax.annotate("", xy=(1, g2[1]), xytext=(0, g2[0]),
                arrowprops=dict(arrowstyle="<->", color="gray", lw=1.2))
    ax.text(0.5, (g2[0] + g2[1]) / 2 + 0.03,
            f"Δ=+{b64['delta']:.3f}\nCI[{b64['ci95'][0]:.3f},{b64['ci95'][1]:.3f}]\nh={b64['cohens_h']:.2f}",
            ha="center", fontsize=8.5, bbox=dict(boxstyle="round", fc="#eef3ff", alpha=0.9))
    ax.set_ylabel("G2 both（反规范留出组合）")
    ax.set_ylim(0, 0.72)
    ax.set_title("(A) 组合泛化 G2：π >> patch-AE 基线（per-run 点）")
    ax.grid(alpha=0.25, axis="y")

    # B: 解耦 —— 重建保真 vs 生成
    ax = axes[1]
    x = np.arange(len(arms)); w = 0.36
    b1 = ax.bar(x - w / 2, rt, w, label="重建 roundtrip counter shape", color="#9467bd", alpha=0.85)
    b2 = ax.bar(x + w / 2, g2, w, label="组合生成 G2", color=colors, alpha=0.85)
    for i in range(len(arms)):
        ax.text(x[i] - w / 2, rt[i] + 0.015, f"{rt[i]:.2f}", ha="center", fontsize=8.5)
        ax.text(x[i] + w / 2, g2[i] + 0.015, f"{g2[i]:.2f}", ha="center", fontsize=8.5)
    ax.set_xticks(x); ax.set_xticklabels(arms)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("counter 形状准确率 / G2")
    ax.set_title("(B) 解耦：π 重建最差(0.075)却生成最好(0.549)\n（B2-64 重建 0.95 却生成 0.155）")
    ax.legend(fontsize=8); ax.grid(alpha=0.25, axis="y")

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out = r"D:\Pi\runs\p2\evidence_figure.png"
    fig.savefig(out, dpi=140); plt.close(fig)
    print("saved", out)


if __name__ == "__main__":
    main()
