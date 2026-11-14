"""Summarize C2 Go/No-Go eval JSONs: RD table, paired bootstrap, RD plot.

Usage:
  python scripts/_c2_summarize.py --root runs/c2_go_no_go --out runs/c2_go_no_go/summary
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from collections import defaultdict

import numpy as np


def load_evals(pattern: str):
    out = []
    for p in sorted(glob.glob(pattern)):
        try:
            d = json.load(open(p, encoding="utf-8"))
        except Exception:
            continue
        d["_path"] = p
        out.append(d)
    return out


def paired_bootstrap(a, b, n_boot=2000, seed=0):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    n = min(len(a), len(b))
    a, b = a[:n], b[:n]
    rng = np.random.RandomState(seed)
    diffs = []
    for _ in range(n_boot):
        idx = rng.randint(0, n, n)
        diffs.append(float((a[idx] - b[idx]).mean()))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {"n": int(n), "delta": float((a - b).mean()),
            "ci95": [float(lo), float(hi)], "p_boot_le0": float(np.mean(np.array(diffs) <= 0))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=r"D:\Pi\runs\c2_go_no_go")
    ap.add_argument("--out", default=r"D:\Pi\runs\c2_go_no_go\summary")
    args = ap.parse_args()
    evals = load_evals(os.path.join(args.root, "eval_*.json"))
    rows = []
    for d in evals:
        model = d.get("model", {})
        dim = model.get("dimension_accounting", {})
        lat = d.get("latency", {})
        ps = d.get("psnr", {})
        rows.append({
            "tag": d.get("tag") or os.path.basename(d["_path"]).replace("eval_", "").replace(".json", ""),
            "type": d.get("type"),
            "budget": dim.get("total_dims"),
            "content_dims": dim.get("content_dims"),
            "params_m": model.get("n_params_total_million"),
            "psnr_mean": ps.get("mean"),
            "psnr_std": ps.get("std"),
            "psnr_pooled": ps.get("pooled_mse_psnr"),
            "latency_median_ms": lat.get("median_ms"),
            "latency_p95_ms": lat.get("p95_ms"),
            "ckpt": d.get("ckpt"),
            "per_image_psnr": ps.get("per_image_psnr"),
        })
    # sort by type and budget
    rows.sort(key=lambda r: (str(r["type"]), r["budget"] or 0, str(r["tag"])))
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out + ".json", "w", encoding="utf-8") as f:
        json.dump({"rows": rows, "evals": evals}, f, ensure_ascii=False, indent=2)

    # paired bootstrap for matched budgets c2 vs patchae
    pairs = []
    by_key = defaultdict(dict)
    for r in rows:
        by_key[(r["type"], r["budget"])][r["tag"]] = r
    c2rows = [r for r in rows if r["type"] == "c2"]
    parows = [r for r in rows if r["type"] == "patchae"]
    for c in c2rows:
        for p in parows:
            if c["budget"] and p["budget"] == c["budget"] and c["per_image_psnr"] and p["per_image_psnr"]:
                bs = paired_bootstrap(c["per_image_psnr"], p["per_image_psnr"])
                pairs.append({"c2": c["tag"], "patchae": p["tag"], "budget": c["budget"], **bs})

    # markdown table
    lines = ["# C2 Go/No-Go summary", "", "| tag | type | total dims | content dims | params M | PSNR mean | PSNR pooled | latency median ms |", "|---|---|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        lines.append(f"| {r['tag']} | {r['type']} | {r['budget']} | {r['content_dims']} | "
                     f"{r['params_m']:.3f} | {r['psnr_mean']:.3f} | {r['psnr_pooled']:.3f} | "
                     f"{r['latency_median_ms'] if r['latency_median_ms'] is not None else '-'} |")
    lines += ["", "## Paired bootstrap (C2 - patchAE, same budget)", ""]
    for p in pairs:
        lines.append(f"- {p['c2']} vs {p['patchae']} @ {p['budget']}: Δ={p['delta']:+.3f} dB, "
                     f"95% CI [{p['ci95'][0]:+.3f}, {p['ci95'][1]:+.3f}], n={p['n']}")
    with open(args.out + ".md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    # RD plot
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(5.2, 3.6), dpi=160)
        for fam, color, marker in (("c2", "#d62728", "o"), ("patchae", "#1f77b4", "s")):
            xs, ys, labels = [], [], []
            for r in rows:
                if r["type"] == fam and r["budget"] and r["psnr_mean"] is not None:
                    xs.append(r["budget"]); ys.append(r["psnr_mean"]); labels.append(r["tag"])
            if xs:
                order = np.argsort(xs)
                ax.plot(np.array(xs)[order], np.array(ys)[order], marker=marker, color=color,
                        label=("C2 Gaussian primitives" if fam == "c2" else "8×8 patch AE"),
                        linewidth=1.8, markersize=5)
        ax.axhline(30.0, color="gray", linestyle="--", linewidth=1, label="G1 = 30 dB")
        ax.set_xscale("log", base=2)
        ax.set_xticks([1024, 2048, 4096])
        ax.set_xticklabels(["1024", "2048", "4096"])
        ax.set_xlabel("Latent dimension (total: content + geometry)")
        ax.set_ylabel("Val PSNR (dB)")
        ax.set_title("C2 reconstruction-only RD curve")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(os.path.join(args.root, "rd_curve.png"))
    except Exception as e:
        print("[plot] skipped:", e)

    print("\n".join(lines))
    print("saved", args.out + ".json", args.out + ".md")


if __name__ == "__main__":
    main()
