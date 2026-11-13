"""正式 A 组汇总：val-loss 曲线（6 run）+ 若已有 metrics.json 则出 KID/CLIP/多样性表并按 §0 判据评估。
用法：python scripts/_full_summarize.py
"""
import csv
import json
import os

import numpy as np

ROOT = r"D:\Pi\runs\_full"
RUNS = ["pi_v2a_s0", "pi_v2a_s1", "pi_v2b_s0", "pi_s0", "dit_s0", "mmdit_s0"]
ARM = {"pi_v2a_s0": "pi_v2a", "pi_v2a_s1": "pi_v2a", "pi_v2b_s0": "pi_v2b",
       "pi_s0": "pi", "dit_s0": "dit", "mmdit_s0": "mmdit"}


def read_csv(p):
    if not os.path.exists(p):
        return []
    rows = []
    with open(p, encoding="utf-8") as f:
        r = csv.reader(f); next(r, None)
        for row in r:
            try: rows.append((int(float(row[0])), float(row[1])))
            except ValueError: pass
    return rows


def val_at(rows, step):
    d = dict(rows); ks = sorted(d)
    if not ks: return None
    k = min(ks, key=lambda x: abs(x - step))
    return d[k]


def main():
    vals = {r: read_csv(os.path.join(ROOT, r, "val_loss.csv")) for r in RUNS}
    print("## val-flow-loss (held-out 230)")
    print("| run | arm | @20k | @40k | @60k | @80k | best |")
    print("|---|---|---|---|---|---|---|")
    for r in RUNS:
        rows = vals[r]
        best = min(rows, key=lambda x: x[1]) if rows else None
        bs = f"{best[0]/1000:.0f}k:{best[1]:.4f}" if best else "-"
        def g(s):
            x = val_at(rows, s); return f"{x:.4f}" if x is not None else "-"
        print(f"| {r} | {ARM[r]} | {g(20000)} | {g(40000)} | {g(60000)} | {g(80000)} | {bs} |")

    try:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.figure(figsize=(9, 5))
        for r in RUNS:
            rows = vals[r]
            if rows:
                plt.plot([x for x, _ in rows], [y for _, y in rows], marker="o", ms=3, label=r)
        plt.xlabel("step"); plt.ylabel("val flow loss"); plt.title("Formal A-group val-flow-loss (2200/230)")
        plt.legend(fontsize=8); plt.grid(alpha=0.3); plt.tight_layout()
        out = os.path.join(ROOT, "full_val_loss.png"); plt.savefig(out, dpi=130)
        print("saved", out)
    except Exception as e:
        print("plot skipped", repr(e))

    mp = os.path.join(ROOT, "metrics.json")
    if not os.path.exists(mp):
        print("(no metrics.json yet)")
        return
    M = json.load(open(mp, encoding="utf-8"))
    print("\n## image eval (KID-CLIP lower better / CLIP higher better / diversity higher better)")
    print("| run | n | KID-CLIP | CLIP-score | diversity |")
    print("|---|---|---|---|---|")
    for k, v in M.items():
        dv = f"{v['diversity']:.4f}" if v.get("diversity") is not None else "-"
        print(f"| {k} | {v['n']} | {v['kid_clip']:.5f} | {v['clip_score']:.4f} | {dv} |")

    def agg(arm):
        rs = [M[r] for r in RUNS if ARM[r] == arm and r in M]
        if not rs: return None
        return {k: float(np.mean([x[k] for x in rs])) for k in ("kid_clip", "clip_score")}
    base = [a for a in ("dit", "mmdit") if agg(a)]
    print("\n## SECTION-0 verdict (keep pi?)")
    for arm in ("pi_v2a", "pi_v2b"):
        a = agg(arm)
        if not a: continue
        best_kid = min(agg(b)["kid_clip"] for b in base)
        best_clip = max(agg(b)["clip_score"] for b in base)
        kid_pass = a["kid_clip"] <= best_kid * 1.1
        clip_pass = a["clip_score"] >= best_clip - 0.005
        print(f"- {arm}: KID={a['kid_clip']:.5f} vs best*1.1={best_kid*1.1:.5f} -> {'PASS' if kid_pass else 'FAIL'}; "
              f"CLIP={a['clip_score']:.4f} vs best-0.005={best_clip-0.005:.4f} -> {'PASS' if clip_pass else 'FAIL'}")


if __name__ == "__main__":
    main()
