import glob, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = r"D:\Pi\runs\_phase0"
OUT = r"D:\Pi\docs\assets\44_phase0_10k_val.png"
os.makedirs(os.path.dirname(OUT), exist_ok=True)
fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=160)
colors = {"pi_base": "#1f77b4", "pi_op": "#2ca02c", "pi_pos": "#d62728", "pi_pos_op": "#ff7f0e",
          "pi_op_geo_10k": "#9467bd", "dit_ref_10k": "#7f7f7f", "pi_base_20k": "#1f77b4", "pi_op_20k": "#2ca02c"}
labels = {"pi_base": "π base (legacy op)", "pi_op": "π + bounded op", "pi_pos": "π + Fourier pos",
          "pi_pos_op": "π + pos + bounded", "pi_op_geo_10k": "π + bounded + geo cap", "dit_ref_10k": "DiT (w576, ref)"}
for d in sorted(glob.glob(os.path.join(ROOT, "*"))):
    name = os.path.basename(d)
    if name not in labels:
        continue
    vp = os.path.join(d, "val_loss.csv")
    if not os.path.exists(vp):
        continue
    v = np.loadtxt(vp, delimiter=",", skiprows=1)
    if v.ndim != 2 or len(v) == 0:
        continue
    ax.plot(v[:, 0] / 1000, v[:, 1], marker="o", ms=3.5, lw=1.8,
            color=colors.get(name), label=labels.get(name, name))
ax.axhline(2.004, color="k", ls="--", lw=1, label="v≡0 (2.004)")
ax.set_xlabel("training step (k)")
ax.set_ylabel("true-holdout val flow loss (lower is better)")
ax.set_title("Phase-0 screening: val loss on guofeng1529 val (153 unseen images)")
ax.grid(alpha=0.25)
ax.legend(fontsize=7.5)
fig.tight_layout()
fig.savefig(OUT)
print("saved", OUT)
