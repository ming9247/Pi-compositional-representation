"""Generate paper/technical-report figures from frozen evidence.

Outputs (docs/assets/paper/):
  fig_mo2_g2.png       mo2 5-seed G2 distribution (bar = mean, dots = runs)
  fig_step1_blind.png  Step1 reviewer recognizability with Wilson 95% CI
  fig_step1_val_loss.png  Step1 val loss curve (best step marked)
"""
from __future__ import annotations

import csv
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = r"D:\Pi"
OUT = os.path.join(ROOT, "docs", "assets", "paper")
os.makedirs(OUT, exist_ok=True)


def load_json(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def fig_mo2():
    d = load_json(os.path.join(ROOT, "runs", "p3", "final_stats.json"))
    order = ["pi_B0", "B2_64", "B2_32f", "T_VAE", "T_1D"]
    labels = ["π B0\n(32×20)", "T-Patch\n(64×10)", "clean 32-tok AE\n(32×20)", "T-VAE\n(64×10)", "T-1D\n(64×10)"]
    means = [d["mean_G2"][k] for k in order]
    runs = [d["per_run_G2"][k] for k in order]
    colors = ["#2a6fdb", "#b0b7c3", "#7f8c9a", "#a7b8d8", "#c4c9d4"]
    fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=180)
    x = np.arange(len(order))
    bars = ax.bar(x, means, color=colors, edgecolor="black", linewidth=0.6, width=0.62, zorder=2)
    for i, vals in enumerate(runs):
        ax.scatter(np.full(len(vals), i), vals, color="black", s=18, zorder=3, alpha=0.8)
        ax.plot([i - 0.18, i + 0.18], [np.mean(vals)] * 2, color="black", linewidth=2, zorder=4)
    for i, v in enumerate(means):
        ax.text(i, v + 0.018, f"{v:.3f}", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylabel("G2 (held-out compositional accuracy)", fontsize=10)
    ax.set_ylim(0, 0.78)
    ax.grid(axis="y", alpha=0.25)
    ax.set_title("mo2: π vs patch/VAE representations (5 training seeds)", fontsize=11)
    fig.tight_layout()
    p = os.path.join(OUT, "fig_mo2_g2.png")
    fig.savefig(p)
    plt.close(fig)
    print("saved", p)


def fig_step1_blind():
    d = load_json(os.path.join(ROOT, "runs", "genfloor", "dit_p2_s0", "step1_verdict.json"))
    rows = d["blind"]["reviewers"]
    alias = {"111": "111", "oh": "oh", "zzy": "zzy", "张三": "R4 (Zhang San)"}
    names = [alias.get(r["reviewer"], r["reviewer"]) for r in rows]
    props = [r["proportion"] for r in rows]
    los = [r["wilson95"][0] for r in rows]
    his = [r["wilson95"][1] for r in rows]
    colors = ["#d9534f" if not r["pass_ge_0.50"] else "#2e8b57" for r in rows]
    fig, ax = plt.subplots(figsize=(7.2, 3.6), dpi=180)
    y = np.arange(len(rows))
    ax.barh(y, props, color=colors, edgecolor="black", linewidth=0.5, height=0.55)
    ax.errorbar(props, y, xerr=[np.array(props) - np.array(los), np.array(his) - np.array(props)],
                fmt="none", ecolor="black", elinewidth=1.0, capsize=3)
    ax.axvline(0.5, color="black", linestyle="--", linewidth=1.0)
    for i, r in enumerate(rows):
        ax.text(min(r["wilson95"][1] + 0.02, 1.02), i,
                f'{r["recognizable"]}/{r["n_scored"]} = {r["proportion"]*100:.1f}%',
                va="center", fontsize=8)
    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=9)
    ax.set_xlim(0, 1.1)
    ax.set_xlabel("Recognizable proportion on 64 target images (Wilson 95% CI)", fontsize=9)
    ax.set_title("Step 1 human blind review: 2 of 4 reviewers below 50%", fontsize=11)
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    p = os.path.join(OUT, "fig_step1_blind.png")
    fig.savefig(p)
    plt.close(fig)
    print("saved", p)


def fig_step1_val_loss():
    p_csv = os.path.join(ROOT, "runs", "genfloor", "dit_p2_s0", "val_loss.csv")
    steps, vals = [], []
    with open(p_csv, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            steps.append(int(row["step"])); vals.append(float(row["val_loss"]))
    best_i = int(np.argmin(vals))
    fig, ax = plt.subplots(figsize=(7.2, 3.8), dpi=180)
    ax.plot(steps, vals, color="#2a6fdb", linewidth=1.6)
    ax.scatter([steps[best_i]], [vals[best_i]], color="#d9534f", zorder=3, s=30)
    ax.annotate(f"best step={steps[best_i]}\nval={vals[best_i]:.4f}",
                xy=(steps[best_i], vals[best_i]), xytext=(steps[best_i] + 900, vals[best_i] - 0.12),
                fontsize=8, arrowprops=dict(arrowstyle="->", lw=0.8))
    ax.set_xlabel("Training step", fontsize=9)
    ax.set_ylabel("Validation flow loss", fontsize=9)
    ax.set_title("Step 1 DiT: validation curve (best 34k, final 50k overfits)", fontsize=11)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    p = os.path.join(OUT, "fig_step1_val_loss.png")
    fig.savefig(p)
    plt.close(fig)
    print("saved", p)


def fig_bench128():
    p = os.path.join(ROOT, "runs", "controlled_bench", "summary_128.json")
    if not os.path.exists(p):
        return
    d = load_json(p)
    order = ["pi_t", "patch", "tvae"]
    labels = ["π-T\n(32×20)", "T-Patch\n(8×8×10)", "T-VAE\n(8×8×10)"]
    means = [d["arms"][k]["G2_mean"] for k in order]
    runs = [[d["arms"][k]["per_seed"][str(s)]["G2"] for s in range(5)] for k in order]
    colors = ["#2a6fdb", "#b0b7c3", "#a7b8d8"]
    fig, ax = plt.subplots(figsize=(6.8, 3.9), dpi=180)
    x = np.arange(len(order))
    ax.bar(x, means, color=colors, edgecolor="black", linewidth=0.6, width=0.6, zorder=2)
    for i, vals in enumerate(runs):
        ax.scatter(np.full(len(vals), i), vals, color="black", s=18, zorder=3)
        ax.plot([i - 0.18, i + 0.18], [np.mean(vals)] * 2, color="black", linewidth=2, zorder=4)
    for i, v in enumerate(means):
        ax.text(i, v + 0.015, f"{v:.3f}", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylabel("G2 (held-out compositional accuracy)", fontsize=9)
    ax.set_ylim(0, 0.72)
    ax.grid(axis="y", alpha=0.25)
    ax.set_title("mo2 at 128²: π-T vs patch/VAE (5 generator seeds)", fontsize=11)
    fig.tight_layout()
    p = os.path.join(OUT, "fig_bench128_g2.png")
    fig.savefig(p)
    plt.close(fig)
    print("saved", p)


if __name__ == "__main__":
    fig_mo2()
    fig_step1_blind()
    fig_step1_val_loss()
    fig_bench128()
