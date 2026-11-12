"""T-Patch@32 token 对照图（π vs B2-64 vs B2-32）-> runs/p2/b2t32_report.png"""
import json

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def main():
    d = json.load(open(r"D:\Pi\runs\p2\b2t32_compare.json", encoding="utf-8"))
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.4))
    fig.suptitle("T-Patch token 数对照：π(32tok20d) vs B2-64(64tok10d) vs B2-32(32tok20d)", fontsize=13.5, fontweight="bold")

    # Panel A: G2
    ax = axes[0]
    groups = ["π B0\n32tok×20d", "B2-64\n64tok×10d", "B2-32\n32tok×20d"]
    data = [d["pi"]["G2_per_run"], d["B2_64tok"]["G2_per_run"], d["B2_32tok"]["G2_per_run"]]
    ax.boxplot(data, tick_labels=groups, widths=0.5, showmeans=True)
    for i, vals in enumerate(data):
        x = np.random.default_rng(0).normal(i + 1, 0.045, len(vals))
        ax.scatter(x, vals, s=45, zorder=3, color=["#1f77b4", "#ff7f0e", "#2ca02c"][i])
    for i, m in enumerate([d["pi"]["G2_mean"], d["B2_64tok"]["G2_mean"], d["B2_32tok"]["G2_mean"]]):
        ax.text(i + 1, m + 0.02, f"{m:.3f}", ha="center", fontsize=9)
    ax.set_ylabel("G2 both (反规范留出)")
    ax.set_title(f"G2: π={d['pi']['G2_mean']:.3f}  B2-64={d['B2_64tok']['G2_mean']:.3f}  B2-32={d['B2_32tok']['G2_mean']:.3f}")
    ax.grid(alpha=0.25, axis="y")

    # Panel B: AE roundtrip counter shape（表征上限）
    ax = axes[1]
    labels = ["64-token AE\nroundtrip", "32-token AE\nroundtrip"]
    vals = [d["ae_ceiling"]["B2_64_roundtrip_counter_shape"], d["ae_ceiling"]["B2_32_roundtrip_counter_shape"]]
    bars = ax.bar(labels, vals, color=["#ff7f0e", "#2ca02c"], alpha=0.85)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.2f}", ha="center")
    ax.axhline(d["pi"]["G2_mean"], color="#1f77b4", ls="--", lw=1.5, label=f"π G2={d['pi']['G2_mean']:.3f}")
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("counter 物体 shape 准确率")
    ax.set_title("AE 重建对 counter 形状的保真上限\n(32-token 粗网格 AE 仅 0.30 → 额外压低 T-Patch)")
    ax.legend(fontsize=8); ax.grid(alpha=0.25, axis="y")

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out = r"D:\Pi\runs\p2\b2t32_report.png"
    fig.savefig(out, dpi=140); plt.close(fig)
    print("saved", out)


if __name__ == "__main__":
    main()
