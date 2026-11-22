"""P2 G1/G2 汇总：读取 runs/gen_improve/evals/{arm}_s{seed}/eval.json，输出 G2 均值/范围与判定。

用法：D:\\Pi\\.venv\\Scripts\\python.exe scripts\\p2_gate_report.py
"""
from __future__ import annotations

import json
import os

ROOT = r"D:\Pi"
EV = os.path.join(ROOT, "runs", "gen_improve", "evals")
OUT = os.path.join(ROOT, "runs", "gen_improve", "summary_p2.json")


def load(arm, seed):
    p = os.path.join(EV, f"{arm}_s{seed}", "eval.json")
    if not os.path.exists(p):
        return None
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def summarize(arm, seeds):
    rows = []
    for s in seeds:
        d = load(arm, s)
        if d:
            rows.append({
                "seed": s,
                "G1": d["summary"]["G1_both"],
                "G2": d["summary"]["G2_both"],
                "shape": d["g2_decomposition"]["counter_object"]["shape_acc"],
                "hue": d["g2_decomposition"]["counter_object"]["hue_acc"],
                "snap": d["g2_decomposition"]["counter_object"]["snap_to_canonical_shape_rate"],
                "cal": d["calibration"]["both_acc"],
            })
    if not rows:
        return None
    g2 = [r["G2"] for r in rows]
    return {"n_seeds": len(rows), "G2_mean": sum(g2) / len(g2), "G2_min": min(g2),
            "G2_max": max(g2), "per_seed": rows}


def main():
    base = summarize("gen0", range(5))  # gen0 may not exist; use docs/64 values below
    arms = {a: summarize(a, range(5)) for a in ("gen1", "gen2", "gen3", "gen4")}
    summary = {"protocol": "docs/68_Generator条件分离与对象绑定_预注册_v1.md",
               "baseline_docs64": {"G2_mean": 0.441, "G2_min": 0.295, "G2_max": 0.635, "n_seeds": 5},
               "arms": {k: v for k, v in arms.items() if v}}
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("arm  n  G2_mean  G2_min  G2_max  per-seed")
    for k, v in summary["arms"].items():
        print(f"{k}  {v['n_seeds']}  {v['G2_mean']:.3f}  {v['G2_min']:.3f}  {v['G2_max']:.3f}  "
              + ", ".join(f"s{r['seed']}={r['G2']:.3f}" for r in v["per_seed"]))
    print("saved", OUT)


if __name__ == "__main__":
    main()
