"""Summarize qwen15k C 20k seed-variance runs and apply docs/47 C gate."""
from __future__ import annotations
import argparse, csv, json, os, statistics


def read_valid(path):
    rows = []
    with open(path, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            rows.append((int(float(r["step"])), float(r["val_loss"])))
    if not rows:
        raise SystemExit(f"empty: {path}")
    best = min(rows, key=lambda x: x[1])
    return {"best_val": best[1], "best_step": best[0], "final_val": rows[-1][1], "n_points": len(rows)}


def group(root, name, seeds):
    out = []
    for s in seeds:
        d = os.path.join(root, f"{name}_seed{s}" if s != 0 else name)
        vp = os.path.join(d, "val_loss.csv")
        if not os.path.exists(vp):
            out.append({"seed": s, "status": "missing"})
            continue
        x = read_valid(vp); x.update({"seed": s, "status": "ok", "dir": d}); out.append(x)
    return out


def mean_sd(vals):
    if not vals: return {"n": 0, "mean": None, "sd": None}
    return {"n": len(vals), "mean": float(statistics.mean(vals)),
            "sd": float(statistics.stdev(vals)) if len(vals) > 1 else 0.0,
            "min": float(min(vals)), "max": float(max(vals))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=r"runs\_qwen15k")
    ap.add_argument("--out", default=r"runs\_review47\c_seed_summary.json")
    args = ap.parse_args()
    configs = {
        "none_bounded_off": {"prefix": "scan_pi_op_20k", "seeds": [0, 1, 2]},
        "fourier_bounded_off": {"prefix": "abl20_p1_o1_g0", "seeds": [0, 1, 2]},
        "dit_ref": {"prefix": "scan_dit_ref_20k", "seeds": [0, 1, 2]},
    }
    out = {"root": os.path.abspath(args.root), "configs": {}}
    for key, cfg in configs.items():
        runs = group(args.root, cfg["prefix"], cfg["seeds"])
        vals = [r["best_val"] for r in runs if r["status"] == "ok"]
        out["configs"][key] = {"runs": runs, "summary": mean_sd(vals)}
    none = out["configs"]["none_bounded_off"]["summary"]
    four = out["configs"]["fourier_bounded_off"]["summary"]
    if none["n"] >= 2 and four["n"] >= 2:
        deltas = []
        for a, b in zip(out["configs"]["none_bounded_off"]["runs"], out["configs"]["fourier_bounded_off"]["runs"]):
            if a["status"] == "ok" and b["status"] == "ok":
                deltas.append({"seed": a["seed"], "delta_none_minus_fourier": a["best_val"] - b["best_val"]})
        delta20 = none["mean"] - four["mean"]
        sd_max = max(none["sd"], four["sd"])
        pos = sum(1 for d in deltas if d["delta_none_minus_fourier"] > 0)
        gate_hi = max(0.022, 2 * sd_max)
        if delta20 >= gate_hi and pos >= 2:
            verdict = "PASS"
        elif delta20 < 0.011 or pos < 2:
            verdict = "FAIL"
        else:
            verdict = "GRAY"
        out["c_gate"] = {"delta20": float(delta20), "sd_max": float(sd_max),
                         "direction_positive": pos, "n_pairs": len(deltas),
                         "threshold": float(gate_hi), "verdict": verdict, "deltas": deltas}
    else:
        out["c_gate"] = {"verdict": "INCOMPLETE", "reason": "missing runs"}
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump(out, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    lines = ["# qwen15k C 20k seed-variance summary", "", "| config | n | mean best val | SD | min | max |", "|---|---:|---:|---:|---:|---:|"]
    for k, v in out["configs"].items():
        s = v["summary"]
        lines.append(f"| {k} | {s['n']} | {s['mean']:.4f} | {s['sd']:.4f} | {s['min']:.4f} | {s['max']:.4f} |")
    g = out["c_gate"]
    lines += ["", f"delta20 = {g.get('delta20')}, SD_max = {g.get('sd_max')}, threshold = max(0.022, 2*SD_max) = {g.get('threshold')}, direction + = {g.get('direction_positive')}/{g.get('n_pairs')}, **C gate: {g.get('verdict')}**.", ""]
    open(args.out.replace(".json", ".md"), "w", encoding="utf-8").write("\n".join(lines))
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
