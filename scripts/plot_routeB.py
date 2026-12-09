"""画'全局表示 @128²：重建保真 vs 组合泛化 G2'散点图，凸显二者不相关、因子化才是 G2 杠杆。"""
import sys
import json
import numpy as np
sys.path.insert(0, r"D:\Pi")

# recon 来自 diag_routeB_recon.py；G1/G2 来自 controlled_bench summary_128 + pi_adapt(原生128 A2-CB)
recon = {r["rep"]: r["psnr"] for r in json.load(open(r"D:\Pi\runs\griddecode_diag\routeB_recon_128.json", encoding="utf-8"))}
pts = [
    # label, recon_key, G1, G2, color
    ("pi_t (smooth π, 32 slots)", "pi_t (smooth π 32slots)", 0.933, 0.168, "#d62728"),
    ("patch (conv AE 8×8)", "patch (conv AE 8x8)", 1.000, 0.022, "#7f7f7f"),
    ("tvae (conv VAE 8×8)", "tvae (conv VAE 8x8)", 1.000, 0.441, "#1f77b4"),
    ("A2-CB (factorized occ×color)", "A2-CB factorized (native128)", 1.000, 0.985, "#2ca02c"),
]
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 5.2))
    for lab, rk, g1, g2, c in pts:
        x = recon[rk]
        ax.scatter(x, g2, s=180, color=c, edgecolor="k", zorder=3)
        ax.annotate(f"{lab}\n(recon {x:.1f}dB, G2 {g2:.2f})", (x, g2),
                    textcoords="offset points", xytext=(8, 8), fontsize=9)
    ax.axhline(1.0, ls="--", color="green", alpha=0.5, label="G1 (seen) ≈ 1.0")
    ax.axhspan(0.1, 0.5, color="orange", alpha=0.08)
    ax.set_xlabel("reconstruction PSNR @128² (fidelity)")
    ax.set_ylabel("G2 held-out (compositional generalization)")
    ax.set_title("Global (non-tiled) representations @128²:\nhigh-freq conv breaks recon cliff but NOT composition; factorization is the G2 lever")
    ax.set_ylim(-0.05, 1.08)
    ax.grid(alpha=0.3); ax.legend(loc="center right")
    fig.tight_layout()
    fig.savefig(r"D:\Pi\runs\griddecode_diag\routeB_fidelity_vs_G2.png", dpi=130)
    plt.close(fig)
    print("saved routeB_fidelity_vs_G2.png")
except Exception as e:
    print("plot fail", e)
