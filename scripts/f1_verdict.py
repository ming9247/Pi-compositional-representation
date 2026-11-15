"""F1 Phase C 唯一归档脚本（docs/51 §0.4）。

读取 C1 训练/评测输出、C2 质量地板/盲看、G 阶段指标，按预注册判据生成
runs/f1_setgen/c1_curve.json 与 runs/f1_setgen/verdict.json。

用法：
  D:\\Pi\\.venv\\Scripts\\python.exe scripts\\f1_verdict.py `
    --c1-dir runs\\f1_setgen\\c1 --c2-r runs\\f1_setgen\\c2_r.json `
    --c2-blind runs\\f1_setgen\\c2\\blind_scores.csv `
    --c2-key runs\\f1_setgen\\c2\\blind_key.csv `
    --g runs\\f1_setgen\\c3_metrics.json [--g2 runs\\f1_setgen\\g2.json] `
    --out runs\\f1_setgen\\verdict.json
"""
from __future__ import annotations

import argparse
import csv
import datetime as _dt
import glob
import json
import math
import os
import sys

import numpy as np


def _load_json(path):
    if not path or not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _wilson(k, n, z=1.959963984540054):
    if n <= 0:
        return None
    p = k / n
    den = 1 + z * z / n
    center = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [max(0.0, center - half), min(1.0, center + half)]


def _read_val_loss(path):
    if not os.path.exists(path):
        return None
    rows = []
    with open(path, encoding="utf-8") as f:
        r = csv.DictReader(f)
        for x in r:
            try:
                rows.append({"step": int(x["step"]), "val_loss": float(x["val_loss"])})
            except Exception:
                pass
    return rows


def _arm_points(c1_dir, arm, seed):
    base = os.path.join(c1_dir, f"{arm}_s{seed}")
    eval_path = os.path.join(c1_dir, f"eval_{arm}_s{seed}.json")
    ev = _load_json(eval_path)
    rows = _read_val_loss(os.path.join(base, "val_loss.csv"))
    if ev is None or rows is None or len(rows) < 20:
        return {"available": False, "eval_path": eval_path,
                "val_loss_exists": rows is not None,
                "n_val_points": len(rows) if rows else 0}
    losses = np.asarray([r["val_loss"] for r in rows], dtype=np.float64)
    last3 = losses[-3:].tolist()
    p05 = ((ev.get("velocity_dim_std") or {}).get("p05"))
    finite = bool(np.isfinite(losses).all() and np.isfinite(ev.get("loss", {}).get("mean", np.nan)))
    collapse = (not finite) or bool(p05 is not None and p05 <= 1e-4) or not all(x < 1.95 for x in last3)
    return {
        "available": True,
        "eval_path": eval_path,
        "eval_mean": float(ev["loss"]["mean"]),
        "eval_median": float(ev["loss"]["median"]),
        "eval_ci95_mean": ev.get("bootstrap", {}).get("ci95_mean"),
        "steps_done": ev.get("steps_done"),
        "val_loss_last3": last3,
        "val_loss_last": float(losses[-1]),
        "velocity_dim_std_p05": p05,
        "all_finite": finite,
        "collapse": collapse,
        "n_val_points": int(len(losses)),
    }


def read_c1(c1_dir):
    by_seed = {}
    for seed in (0, 1):
        by_seed[seed] = {
            "dit": _arm_points(c1_dir, "dit", seed),
            "setgen": _arm_points(c1_dir, "setgen", seed),
        }
    complete = all(v["dit"].get("available") and v["setgen"].get("available") for v in by_seed.values())
    if not complete:
        return {"status": "INCOMPLETE", "seeds": by_seed, "reason": "missing eval or val_loss (need 2 seeds × 2 arms)"}
    deltas = {}
    for seed, v in by_seed.items():
        deltas[str(seed)] = v["setgen"]["eval_mean"] - v["dit"]["eval_mean"]
    vals = np.asarray(list(deltas.values()), dtype=np.float64)
    mean_delta = float(vals.mean())
    max_delta = float(vals.max())
    any_collapse = any(v[a]["collapse"] for v in by_seed.values() for a in ("dit", "setgen"))
    if any_collapse:
        status, reason = "FAIL", "at least one arm collapsed"
    elif mean_delta <= 0.005 and max_delta <= 0.020:
        status, reason = "PASS", "mean Δ ≤ +0.005 and max Δ_seed ≤ +0.020"
    elif mean_delta <= 0.020:
        status, reason = "GRAY", "mean Δ ≤ +0.020 but PASS threshold not met"
    else:
        status, reason = "FAIL", "mean Δ > +0.020"
    return {"status": status, "reason": reason, "seeds": by_seed,
            "delta_by_seed": deltas, "mean_delta": mean_delta, "max_delta": max_delta,
            "any_collapse": any_collapse}


def _read_blind(scores_path, key_path):
    if not scores_path or not os.path.exists(scores_path) or not key_path or not os.path.exists(key_path):
        return None
    with open(key_path, encoding="utf-8-sig") as f:
        key = {r["image_id"]: r["arm"] for r in csv.DictReader(f)}
    counts = {}
    with open(scores_path, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            arm = key.get(r.get("image_id", ""))
            if arm is None:
                continue
            val = str(r.get("recognizable_0_1", "")).strip()
            if val not in ("0", "1"):
                continue
            counts.setdefault(arm, []).append(int(val))
    out = {}
    for arm, vals in counts.items():
        k, n = sum(vals), len(vals)
        out[arm] = {"recognizable": k, "n": n, "proportion": k / n if n else None,
                    "wilson95": _wilson(k, n) if n else None}
    return {"by_arm": out}

def read_c2(r_path, blind_scores, blind_key):
    r = _load_json(r_path)
    if r is None:
        return {"status": "NOT_RUN", "reason": "c2_r.json missing"}
    try:
        rs = float(r["pi"]["R"])
        rg = float(r["dit"]["R"])
    except Exception:
        return {"status": "FAIL", "reason": "c2_r.json missing R_S/R_G"}
    same_s = (r["pi"].get("same_caption_seed_rms") or {}).get("median")
    same_g = (r["dit"].get("same_caption_seed_rms") or {}).get("median")
    blind = _read_blind(blind_scores, blind_key)
    blind_s = blind["by_arm"].get("setgen", {}) if blind else {}
    blind_g = blind["by_arm"].get("dit", {}) if blind else {}
    ps, pg = blind_s.get("proportion"), blind_g.get("proportion")
    # _b0_quality_floor.py 的 ERROR / 零分母在 JSON 中表现为 error 或 R=None
    if (r["pi"].get("b0_verdict") == "ERROR" or r["dit"].get("b0_verdict") == "ERROR"
            or same_s is None or same_g is None or float(same_s) < 1e-6 or float(same_g) < 1e-6):
        status, reason = "FAIL", "R ERROR or same-caption seed median < 1e-6"
    elif rs < 0.30 or rg < 0.30:
        # docs/51 §0.3：C2 FAIL 判据是「任一 R<0.30 或任一臂盲看 >50% 不可辨认」的析取；
        # R<0.30 是独立 FAIL 条件，不因盲看尚未评分而被挂起为 INCOMPLETE。
        status, reason = "FAIL", "R<0.30 (independent FAIL condition; blind review not required)"
    elif ps is None or pg is None:
        status, reason = "INCOMPLETE", "blind scores incomplete (need reviewer-scored 0/1)"
    elif ps < 0.50 or pg < 0.50:
        status, reason = "FAIL", "blind recognizability <50%"
    elif rs >= 0.50 and rg >= 0.50 and ps >= 0.50 and pg >= 0.50:
        status, reason = "PASS", "R_S/R_G>=0.50 and blind both >=50%"
    else:
        status, reason = "GRAY", "at least one R in [0.30,0.50), no FAIL"
    return {"status": status, "reason": reason, "R_S": rs, "R_G": rg,
            "same_caption_seed_rms_median_S": same_s, "same_caption_seed_rms_median_G": same_g,
            "blind": blind}


def read_g(g_path, g2_path=None):
    g = _load_json(g_path)
    if g is None:
        return {"status": "NOT_RUN", "reason": "c3_metrics.json missing"}
    g1 = g.get("g1", {})
    ci = g1.get("cmmd_ratio_ci95") or (g.get("contrast", {}).get("cmmd_s_over_g", {}) or {}).get("ratio_ci95")
    g1_pass = bool(ci and ci[1] is not None and float(ci[1]) <= 1.10)
    g2 = _load_json(g2_path) if g2_path else None
    g2_pass = bool(g2 and g2.get("status") == "PASS")
    if g1_pass and g2_pass:
        status = "GO"
    elif g1_pass and g2 is None:
        status = "INCOMPLETE"
    else:
        status = "NO_GO"
    return {"status": status, "g1_pass": g1_pass, "g2_pass": g2_pass,
            "g1": g1, "g2": g2}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--c1-dir", default=r"runs/f1_setgen/c1")
    ap.add_argument("--c2-r", default=r"runs/f1_setgen/c2_r.json")
    ap.add_argument("--c2-blind", default=r"runs/f1_setgen/c2/blind_scores.csv")
    ap.add_argument("--c2-key", default=r"runs/f1_setgen/c2/blind_key.csv")
    ap.add_argument("--g", default=r"runs/f1_setgen/c3_metrics.json")
    ap.add_argument("--g2", default=r"runs/f1_setgen/g2.json")
    ap.add_argument("--out", default=r"runs/f1_setgen/verdict.json")
    ap.add_argument("--c1-curve-out", default=r"runs/f1_setgen/c1_curve.json")
    args = ap.parse_args()

    c1 = read_c1(args.c1_dir)
    c2 = read_c2(args.c2_r, args.c2_blind, args.c2_key)
    g = read_g(args.g, args.g2)

    # 唯一归档矩阵（docs/51 §0.4）
    if c1["status"] in ("FAIL",):
        verdict = "F1-NO-GO(val)"
    elif c1["status"] == "INCOMPLETE":
        verdict = "INCOMPLETE"
    elif c2["status"] == "NOT_RUN":
        verdict = "INCOMPLETE"
    elif c1["status"] == "PASS" and c2["status"] == "FAIL":
        verdict = "F1-NO-GO(generation)"
    elif c1["status"] == "PASS" and c2["status"] == "GRAY":
        verdict = "F1-GRAY(descriptive only)"
    elif c2["status"] == "INCOMPLETE":
        verdict = "INCOMPLETE"
    elif c2["status"] == "FAIL":
        verdict = "F1-NO-GO(generation)"
    elif c1["status"] == "GRAY" and c2["status"] == "PASS" and g["status"] == "GO":
        verdict = "F1-CONDITIONAL-GO"
    elif c1["status"] == "PASS" and c2["status"] == "PASS" and g["status"] == "GO":
        verdict = "F1-GO"
    elif c1["status"] == "PASS" and c2["status"] == "PASS" and g["status"] == "NO_GO":
        verdict = "F1-NO-GO"
    else:
        verdict = "INCOMPLETE" if g["status"] == "INCOMPLETE" else "F1-NO-GO"

    out = {
        "schema_version": "f1_verdict_v1",
        "created_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "c1": c1,
        "c2": c2,
        "g": g,
        "verdict": verdict,
        "note": "由 f1_verdict.py 按 docs/51 §0.4 唯一归档；C2/G 未运行或打分不完整时不得填 PASS/FAIL。",
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8", newline="\n") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
        f.write("\n")
    curve = {"schema_version": "f1_c1_curve_v1", "created_utc": out["created_utc"],
             "c1": c1}
    with open(args.c1_curve_out, "w", encoding="utf-8", newline="\n") as f:
        json.dump(curve, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print("verdict:", verdict)
    print("C1:", c1["status"], c1.get("reason"))
    print("C2:", c2["status"], c2.get("reason"))
    print("G:", g["status"])
    print("saved", args.out, args.c1_curve_out)


if __name__ == "__main__":
    main()
