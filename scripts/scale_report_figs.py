"""生成 Scale-1 报告用图：val 曲线 + 关键指标对比。"""
import csv
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = r"D:\Pi"
OUT = r"D:\Pi\docs\assets\paper"
os.makedirs(OUT, exist_ok=True)


def load_val(p):
    d = list(csv.DictReader(open(p)))
    return np.array([int(r["step"]) for r in d]), np.array([float(r["val_loss"]) for r in d])


pi_x, pi_y = load_val(os.path.join(ROOT, "runs/scale/cloud/pi_327m_s0/val_loss.csv"))
dit_x, dit_y = load_val(os.path.join(ROOT, "runs/scale/cloud/dit_314m_s0/val_loss.csv"))

fig, ax = plt.subplots(figsize=(7, 4.2))
ax.plot(pi_x, pi_y, label="π_v2a 327M (lr5e-5)", color="#2a6fb0", lw=2)
ax.plot(dit_x, dit_y, label="DiT 314M (lr1e-4)", color="#d07a1f", lw=2)
ax.scatter([pi_x[pi_y.argmin()]], [pi_y.min()], color="#2a6fb0", zorder=5)
ax.annotate(f"π best {pi_y.min():.4f}@{pi_x[pi_y.argmin()]}", (pi_x[pi_y.argmin()], pi_y.min()),
            textcoords="offset points", xytext=(-10, 8), fontsize=8, color="#2a6fb0")
ax.scatter([dit_x[dit_y.argmin()]], [dit_y.min()], color="#d07a1f", zorder=5)
ax.annotate(f"DiT best {dit_y.min():.4f}@{dit_x[dit_y.argmin()]}", (dit_x[dit_y.argmin()], dit_y.min()),
            textcoords="offset points", xytext=(-10, -14), fontsize=8, color="#d07a1f")
ax.set_xlabel("step"); ax.set_ylabel("val flow-loss (lower better)")
ax.set_title("Scale-1 val-flow: π(327M) vs DiT(314M), qwen30k, 80k")
ax.grid(alpha=0.3); ax.legend(fontsize=8); fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig_scale1_val.png"), dpi=140); plt.close(fig)

# metrics bars
kid = json.load(open(os.path.join(ROOT, "runs/scale/cloud/kid_final.json")))
pim = json.load(open(os.path.join(ROOT, "runs/scale/cloud/extracted/samples/pi_327m/metrics.json")))
ditm = json.load(open(os.path.join(ROOT, "runs/scale/cloud/extracted/samples/dit_314m/metrics.json")))
metrics = ["R (caption\nsens.)", "KID-CLIP↓", "CLIP↑", "diversity↑"]
pi_v = [pim["R"], kid["pi_327m"]["kid_clip"], kid["pi_327m"]["clip_score"], kid["pi_327m"]["diversity"]]
dit_v = [ditm["R"], kid["dit_314m"]["kid_clip"], kid["dit_314m"]["clip_score"], kid["dit_314m"]["diversity"]]
x = np.arange(len(metrics)); w = 0.36
fig, ax = plt.subplots(figsize=(7, 4.2))
b1 = ax.bar(x - w / 2, pi_v, w, label="π 327M", color="#2a6fb0")
b2 = ax.bar(x + w / 2, dit_v, w, label="DiT 314M", color="#d07a1f")
for b in list(b1) + list(b2):
    ax.annotate(f"{b.get_height():.3f}", (b.get_x() + b.get_width() / 2, b.get_height()),
                ha="center", va="bottom", fontsize=8)
ax.set_xticks(x); ax.set_xticklabels(metrics); ax.set_title("Scale-1 sample metrics (16cap x 4seed)")
ax.legend(fontsize=8); ax.grid(axis="y", alpha=0.3); fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig_scale1_metrics.png"), dpi=140); plt.close(fig)
print("figs saved to", OUT)
