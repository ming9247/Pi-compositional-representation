"""docs/29 C1/C2 结果图：左=筛选(C1/C2 π B0 G1/G2)，右=正式对照(C2: π vs B2-64 各 run 的 G2)。
读 runs/task2v4/eval_*_screen/summary.json 与 eval_c2_formal/summary.json。
用法: & $py scripts\\v4_make_figure.py
"""
from __future__ import annotations
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = r"D:\Pi"
OUT = os.path.join(ROOT, "runs", "task2v4", "v4_summary.png")


def load(p):
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else None


def main():
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))

    # ---- panel 1: screening
    ax = axes[0]
    tasks, g1s, g2s = [], [], []
    for t in ("c1", "c2"):
        s = load(os.path.join(ROOT, "runs", "task2v4", f"eval_{t}_screen", "summary.json"))
        if s and s["runs"]:
            tasks.append(t.upper()); g1s.append(s["runs"][0]["G1_all"]); g2s.append(s["runs"][0]["G2_all"])
    x = np.arange(len(tasks)); w = 0.35
    ax.bar(x - w / 2, g1s, w, label="G1 (seen)", color="#4C72B0")
    ax.bar(x + w / 2, g2s, w, label="G2 (held-out)", color="#DD8452")
    ax.axhspan(0.10, 0.50, color="green", alpha=0.10, label="G2 window 10-50%")
    ax.axhline(0.90, color="#4C72B0", ls="--", lw=1, label="G1 gate 0.90")
    for i, (a, b) in enumerate(zip(g1s, g2s)):
        ax.text(i - w / 2, a + 0.02, f"{a:.3f}", ha="center", fontsize=9)
        ax.text(i + w / 2, b + 0.02, f"{b:.3f}", ha="center", fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels([f"{t} (π B0 s0)" for t in tasks])
    ax.set_ylim(0, 1.08); ax.set_ylabel("accuracy (all objects correct)")
    ax.set_title("G1 screening: C1 fails G2, C2 qualifies")
    ax.legend(fontsize=8, loc="upper right")

    # ---- panel 2: formal C2
    ax = axes[1]
    s = load(os.path.join(ROOT, "runs", "task2v4", "eval_c2_formal5", "summary.json"))
    if s and s["runs"]:
        pi = sorted([r for r in s["runs"] if "_pi_s" in r["arm"]], key=lambda r: r["arm"])
        b2 = sorted([r for r in s["runs"] if "_b2_s" in r["arm"]], key=lambda r: r["arm"])
        groups = [("π B0", pi, "#4C72B0"), ("B2-64", b2, "#C44E52")]
        xt, xl = [], []
        pos = 0
        for gi, (name, rs, col) in enumerate(groups):
            vals = [r["G2_all"] for r in rs]
            ax.bar(pos, np.mean(vals), 0.6, color=col, alpha=0.75,
                   label=f"{name} mean={np.mean(vals):.3f}" if vals else name)
            ax.scatter([pos + (i - (len(vals) - 1) / 2) * 0.13 for i in range(len(vals))],
                       vals, color="k", zorder=3, s=24)
            xt.append(pos); xl.append(name); pos += 1
        ax.axhspan(0.10, 0.50, color="green", alpha=0.10)
        ax.set_xticks(xt); ax.set_xticklabels(xl)
        ax.set_ylabel("G2 (held-out, all objects correct)")
        ax.set_title("C2 formal: π B0 vs B2-64 (5 training seeds)")
        ax.legend(fontsize=8, loc="upper right")
        ax.set_ylim(0, 1.0)

    fig.tight_layout()
    fig.savefig(OUT, dpi=130)
    print("saved", OUT)


if __name__ == "__main__":
    main()
