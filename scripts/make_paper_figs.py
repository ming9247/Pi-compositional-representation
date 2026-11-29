"""生成/重排论文图（LaTeX-ready，PDF+PNG，单栏尺寸，字号 8）。
- fig_mo2_g2: mo2 五臂 G2（per-run 点 + 均值），数据取自 docs/62 Table。
- fig_step1_blind: Step-1 四评审可辨认比例 + Wilson 95% CI + 50% 线。
- fig_scale1_val / fig_scale1_metrics: 重画为矢量 PDF。
"""
import csv
import json
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = r"D:\Pi"
OUT = os.path.join(ROOT, "docs", "assets", "paper")
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8,
                     "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "pdf.fonttype": 42, "ps.fonttype": 42})


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"), bbox_inches="tight", dpi=300)
    plt.close(fig)


# ---- Fig: mo2 G2 ----
mo2 = {
    "π":       [0.475, 0.6225, 0.6625, 0.6775, 0.6375],
    "T-Patch": [0.0975, 0.200, 0.1675, 0.115, 0.1025],
    "CleanAE32": [0.075, 0.025, 0.040, 0.1025, 0.000],
    "T-VAE":   [0.375, 0.400, 0.320, 0.325, 0.225],
    "T-1D":    [0.3575, 0.275, 0.200, 0.3375, 0.250],
}
names = list(mo2.keys())
means = [float(np.mean(mo2[n])) for n in names]
fig, ax = plt.subplots(figsize=(3.4, 2.5))
colors = ["#2a6fb0", "#888", "#bbb", "#6aa84f", "#9a6fb0"]
ax.bar(range(len(names)), means, color=colors, width=0.6, alpha=0.85, zorder=1)
rng = np.random.default_rng(0)
for i, n in enumerate(names):
    xs = i + rng.uniform(-0.12, 0.12, len(mo2[n]))
    ax.scatter(xs, mo2[n], s=10, color="black", zorder=3)
    ax.annotate(f"{means[i]:.3f}", (i, means[i]), textcoords="offset points",
                xytext=(0, 3), ha="center", fontsize=7)
ax.set_xticks(range(len(names)))
ax.set_xticklabels(["π", "T-Patch", "CleanAE32", "T-VAE", "T-1D"], rotation=15)
ax.set_ylabel("G2 (held-out compositional acc.)")
ax.set_title("mo2: 5 seeds x 5 representations")
ax.set_ylim(0, 0.72); ax.grid(axis="y", alpha=0.3)
save(fig, "fig_mo2_g2")

# ---- Fig: Step-1 blind Wilson CI ----
counts = {"R1": (11, 64), "R2": (59, 64), "R3": (57, 64), "R4": (1, 64)}  # R1=111,R2=oh,R3=zzy,R4=张三


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    hw = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - hw) / d, (c + hw) / d, p


labels = list(counts.keys())
ps = [counts[l][0] / counts[l][1] for l in labels]
los = [wilson(*counts[l])[0] for l in labels]
his = [wilson(*counts[l])[1] for l in labels]
fig, ax = plt.subplots(figsize=(3.4, 2.5))
x = range(len(labels))
ax.bar(x, ps, color="#d07a1f", width=0.55, alpha=0.85)
ax.errorbar(x, ps, yerr=[np.array(ps) - np.array(los), np.array(his) - np.array(ps)],
            fmt="none", ecolor="black", capsize=3, lw=1)
for i, (p, k) in enumerate([(ps[i], list(counts.values())[i][0]) for i in range(4)]):
    ax.annotate(f"{k}/64\n{p*100:.1f}%", (i, his[i]), textcoords="offset points",
                xytext=(0, 2), ha="center", fontsize=6.5)
ax.axhline(0.5, ls="--", color="red", lw=1, label="50% gate")
ax.set_xticks(list(x)); ax.set_xticklabels(labels)
ax.set_ylabel("discernible proportion"); ax.set_ylim(0, 1.05)
ax.set_title("Step-1 human blind (Wilson 95% CI); any <50% → FAIL")
ax.legend(loc="upper left")
save(fig, "fig_step1_blind")

# ---- Re-plot Scale-1 to vector ----
def load_val(p):
    d = list(csv.DictReader(open(p)))
    return np.array([int(r["step"]) for r in d]), np.array([float(r["val_loss"]) for r in d])

pi_x, pi_y = load_val(os.path.join(ROOT, "runs/scale/cloud/pi_327m_s0/val_loss.csv"))
dit_x, dit_y = load_val(os.path.join(ROOT, "runs/scale/cloud/dit_314m_s0/val_loss.csv"))
fig, ax = plt.subplots(figsize=(3.4, 2.5))
ax.plot(pi_x, pi_y, label="π 327M (lr5e-5)", color="#2a6fb0", lw=1.6)
ax.plot(dit_x, dit_y, label="DiT 314M (lr1e-4)", color="#d07a1f", lw=1.6)
ax.set_xlabel("step"); ax.set_ylabel("val flow-loss")
ax.set_title("Scale-1 val-flow (qwen30k, 80k)")
ax.grid(alpha=0.3); ax.legend(loc="upper right")
save(fig, "fig_scale1_val")

kid = json.load(open(os.path.join(ROOT, "runs/scale/cloud/kid_final.json")))
pim = json.load(open(os.path.join(ROOT, "runs/scale/cloud/extracted/samples/pi_327m/metrics.json")))
ditm = json.load(open(os.path.join(ROOT, "runs/scale/cloud/extracted/samples/dit_314m/metrics.json")))
metrics = ["R", "KID-CLIP↓", "CLIP↑", "div↑"]
pi_v = [pim["R"], kid["pi_327m"]["kid_clip"], kid["pi_327m"]["clip_score"], kid["pi_327m"]["diversity"]]
dit_v = [ditm["R"], kid["dit_314m"]["kid_clip"], kid["dit_314m"]["clip_score"], kid["dit_314m"]["diversity"]]
x = np.arange(len(metrics)); w = 0.36
fig, ax = plt.subplots(figsize=(3.4, 2.5))
ax.bar(x - w / 2, pi_v, w, label="π 327M", color="#2a6fb0")
ax.bar(x + w / 2, dit_v, w, label="DiT 314M", color="#d07a1f")
ax.set_xticks(x); ax.set_xticklabels(metrics); ax.set_title("Scale-1 sample metrics")
ax.legend(loc="upper right")
save(fig, "fig_scale1_metrics")

print("paper figs (pdf+png) written to", OUT)
