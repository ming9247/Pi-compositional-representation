"""Scale-1 盲评 verdict 图：左=每评审 per-caption 可辨率 π vs DiT（配对连线）+ 50% 门；右=合并率+Wilson。"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

V = r"D:\Pi\runs\scale\cloud\blind\scale1_verdict.json"
OUT = r"D:\Pi\docs\assets\paper"
plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "pdf.fonttype": 42, "ps.fonttype": 42})
d = json.load(open(V, encoding="utf-8"))
names = list(d["per_reviewer_counts"].keys())
pi = [d["per_reviewer_counts"][n]["pi_327m"]["per_caption_yes"] / 16 for n in names]
dit = [d["per_reviewer_counts"][n]["dit_314m"]["per_caption_yes"] / 16 for n in names]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.9, 2.7), gridspec_kw={"width_ratios": [1.5, 1]})
x = np.arange(len(names))
ax1.plot(x, pi, "o-", color="#2a6fb0", label="π 327M")
ax1.plot(x, dit, "s-", color="#d07a1f", label="DiT 314M")
for i in x:
    ax1.plot([i, i], [pi[i], dit[i]], color="#bbb", lw=0.8, zorder=0)
ax1.axhline(0.5, ls="--", color="red", lw=1)
ax1.set_xticks(x); ax1.set_xticklabels(names, rotation=20, fontsize=6.5)
ax1.set_ylim(0, 1.02); ax1.set_ylabel("per-caption discernible rate")
ax1.set_title("per-rater (paired); DiT ≥ π on 5/5"); ax1.legend(loc="upper left")
ax1.grid(axis="y", alpha=0.3)

arms = d["arms"]
labels = ["π 327M", "DiT 314M"]
rate = [arms["pi_327m"]["per_caption_pooled_rate"], arms["dit_314m"]["per_caption_pooled_rate"]]
w = [arms["pi_327m"]["per_caption_wilson"], arms["dit_314m"]["per_caption_wilson"]]
err = [[rate[i] - w[i][0] for i in range(2)], [w[i][1] - rate[i] for i in range(2)]]
ax2.bar([0, 1], rate, color=["#2a6fb0", "#d07a1f"], width=0.6, yerr=err, capsize=4)
ax2.axhline(0.5, ls="--", color="red", lw=1)
for i, r in enumerate(rate):
    ax2.annotate(f"{r*100:.1f}%", (i, w[i][1]), textcoords="offset points", xytext=(0, 3), ha="center", fontsize=7)
ax2.set_xticks([0, 1]); ax2.set_xticklabels(labels)
ax2.set_ylim(0, 1.02); ax2.set_title("pooled (5 raters) ±Wilson")
fig.tight_layout()
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(OUT, f"fig_scale1_blind_verdict.{ext}"), bbox_inches="tight", dpi=300)
print("saved fig_scale1_blind_verdict.(pdf|png)")
