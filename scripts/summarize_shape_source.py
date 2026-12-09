"""汇总 shape_source 消融：tokenizer 级(psnr/roundtrip/hue-probe) + 生成器级 G2。
用法： & D:\\Pi\\.venv\\Scripts\\python.exe scripts\\summarize_shape_source.py
"""
import json, os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = r"D:\Pi\runs\shape_source"
SRCS = [("mask", "mask\n(oracle)"), ("lum", "lum\n(Y)"), ("lumnorm", "lumnorm\n(Y-norm)"), ("leaky", "leaky\n(R,G)")]


def load(p):
    try:
        return json.load(open(p, encoding="utf-8"))
    except Exception:
        return None


rows = []
for s, label in SRCS:
    tk = load(os.path.join(BASE, s, "eval.json")) or {}
    ge = load(os.path.join(BASE, f"gen_{s}", "eval", "eval.json")) or {}
    summ = ge.get("summary", {})
    cd = ge.get("g2_decomposition", {}).get("counter_object", {})
    rows.append({
        "src": s, "label": label,
        "val_psnr": tk.get("val_psnr"),
        "rt_heldout": tk.get("rt_heldout_both"),
        "rt_counter_shape": tk.get("rt_heldout_counter_shape"),
        "hue_probe": tk.get("hue_probe"),
        "shape_probe": tk.get("shape_probe"),
        "G1": summ.get("G1_both"),
        "G2": summ.get("G2_both"),
        "cnt_hue": cd.get("hue_acc"),
        "cnt_shape": cd.get("shape_acc"),
        "snap": cd.get("snap_to_canonical_shape_rate"),
    })

print(f"{'src':9s} {'psnr':>6s} {'rt_ho':>6s} {'rt_shape':>8s} {'huePrb':>7s} {'shpPrb':>7s} {'G1':>6s} {'G2':>7s} {'cntHue':>7s} {'cntShp':>7s} {'snap':>6s}")
for r in rows:
    def f(x, d=3):
        return f"{x:.{d}f}" if isinstance(x, (int, float)) else "  -  "
    print(f"{r['src']:9s} {f(r['val_psnr'],1):>6s} {f(r['rt_heldout']):>6s} {f(r['rt_counter_shape']):>8s} "
          f"{f(r['hue_probe']):>7s} {f(r['shape_probe']):>7s} {f(r['G1']):>6s} {f(r['G2']):>7s} "
          f"{f(r['cnt_hue']):>7s} {f(r['cnt_shape']):>7s} {f(r['snap']):>6s}")

json.dump(rows, open(os.path.join(BASE, "summary_shape_source.json"), "w", encoding="utf-8"),
          ensure_ascii=False, indent=2)

# figure: G2 bars + tokenizer roundtrip markers
fig, ax = plt.subplots(1, 2, figsize=(12, 4.4))
xs = range(len(rows))
g2 = [r["G2"] if r["G2"] is not None else 0 for r in rows]
cols = ["#2ca02c" if r["src"] == "mask" else ("#d9534f" if r["src"] == "leaky" else "#7f9cc0") for r in rows]
b = ax[0].bar(xs, g2, color=cols)
ax[0].set_xticks(list(xs)); ax[0].set_xticklabels([r["label"] for r in rows], fontsize=9)
ax[0].set_ylim(0, 1.05); ax[0].set_ylabel("G2 held-out compositional acc")
ax[0].set_title("Generator G2 by shape-branch input")
for i, v in enumerate(g2):
    ax[0].text(i, v + 0.02, f"{v:.3f}", ha="center", fontsize=9)
rt = [r["rt_counter_shape"] if r["rt_counter_shape"] is not None else 0 for r in rows]
ax[1].bar(xs, rt, color=cols)
ax[1].set_xticks(list(xs)); ax[1].set_xticklabels([r["label"] for r in rows], fontsize=9)
ax[1].set_ylim(0, 1.05); ax[1].set_ylabel("tokenizer roundtrip counter-shape")
ax[1].set_title("Tokenizer roundtrip (structure fidelity)")
for i, v in enumerate(rt):
    ax[1].text(i, v + 0.02, f"{v:.3f}", ha="center", fontsize=9)
fig.suptitle("E-A: does A2-CB composition need an oracle mask?  (mask → luminance → leaky)", fontsize=11)
plt.tight_layout(rect=[0, 0, 1, 0.93])
out = os.path.join(BASE, "fig_shape_source.png")
plt.savefig(out, dpi=130)
print("saved", out)
