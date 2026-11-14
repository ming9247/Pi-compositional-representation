# -*- coding: utf-8 -*-
"""qwen15k 最终审计：独立重算每个 run 的指标并与 report/summary.json 核对（只读）。

用法: D:\Pi\.venv\Scripts\python.exe -u D:\Pi\runs\_qwen15k\audit\final_audit_check.py
输出: JSON（stdout），并写 final_audit_check.out.json / final_audit_check.out.txt
"""
from __future__ import annotations

import csv
import io
import json
import os
import re
from datetime import datetime

import numpy as np

ROOT = r"D:\Pi\runs\_qwen15k"
AUDIT = os.path.join(ROOT, "audit")
QUEUE = r"D:\Pi\scripts\_qwen15k_queue.ps1"


def read_text_auto(path):
    if not os.path.exists(path):
        return ""
    b = open(path, "rb").read()
    if b.startswith(b"\xff\xfe") or b.startswith(b"\xfe\xff"):
        return b.decode("utf-16")
    if b.startswith(b"\xef\xbb\xbf"):
        return b.decode("utf-8-sig", errors="replace")
    try:
        return b.decode("utf-8")
    except UnicodeDecodeError:
        return b.decode("gbk", errors="replace")


def parse_queue_specs(path=QUEUE):
    s = open(path, encoding="utf-8").read()
    runs = []
    pat = re.compile(
        r'@\{\s*name\s*=\s*"([^"]+)"\s*;\s*arm\s*=\s*"([^"]+)"\s*;\s*steps\s*=\s*(\d+)\s*;\s*maxh\s*=\s*"([^"]+)"\s*;\s*extra\s*=\s*@\((.*?)\)\s*\}',
        re.S)
    for m in pat.finditer(s):
        name, arm, steps, maxh, extra_s = m.groups()
        extra = re.findall(r'"([^"]+)"', extra_s)
        pos = "fourier" if ("--v2_pos" in extra and "fourier" in extra) else "none"
        op = "bounded" if ("--v2_op_mode" in extra and "bounded" in extra) else "legacy"
        geo = "--v2_geo_cap" in extra
        width = 576 if ("--width" in extra and "576" in extra) else 560
        runs.append({"name": name, "arm": arm, "steps": int(steps), "maxh": float(maxh),
                     "v2_pos": pos, "v2_op_mode": op, "v2_geo_cap": geo, "width": width})
    return runs


def read_csv_rows(path):
    if not os.path.exists(path):
        return []
    text = read_text_auto(path)
    if not text:
        return []
    rows = []
    for row in csv.reader(io.StringIO(text)):
        if len(row) < 2:
            continue
        try:
            step = int(float(row[0].strip()))
            val = float(row[1].strip())
        except (ValueError, TypeError):
            continue
        rows.append((step, val))
    return sorted(rows)


def parse_console_config(path):
    text = read_text_auto(path)
    out = {}
    for line in text.splitlines()[:300]:
        if "arm=" in line and "v2_pos=" in line:
            for key in ("arm", "v2_pos", "v2_op_mode"):
                m = re.search(rf"(?<![\w.]){key}=([^\s,]+)", line)
                if m:
                    out[key] = m.group(1).strip()
            m = re.search(r"v2_geo_cap=([^\s,]+)", line)
            if m:
                out["v2_geo_cap"] = m.group(1).lower() in ("true", "1", "yes")
            m = re.search(r"params=([\d.]+)M", line)
            if m:
                out["params_m"] = float(m.group(1))
            m = re.search(r"\bw(\d+)\b", line)
            if m:
                out["width"] = int(m.group(1))
            m = re.search(r"\bL(\d+)\b", line)
            if m:
                out["depth"] = int(m.group(1))
            return out, line.strip()
    return out, None


def finite(x):
    return isinstance(x, (int, float)) and np.isfinite(x)


def analyze_run(spec):
    d = os.path.join(ROOT, spec["name"])
    rec = {"run": spec["name"], "expected": spec, "dir_exists": os.path.isdir(d)}
    files = ["train_console.log", "loss.csv", "val_loss.csv", "model.pt", "model_best.pt", "ckpt.pt"]
    rec["files"] = {f: os.path.exists(os.path.join(d, f)) for f in files}
    rec["file_sizes"] = {f: os.path.getsize(os.path.join(d, f)) for f in files
                         if os.path.exists(os.path.join(d, f))}
    cfg, cfg_line = parse_console_config(os.path.join(d, "train_console.log"))
    rec["console_config"] = cfg
    rec["console_config_line"] = cfg_line

    val_rows = read_csv_rows(os.path.join(d, "val_loss.csv"))
    rec["n_val_points"] = len(val_rows)
    rec["val_first"] = val_rows[0] if val_rows else None
    rec["val_last"] = val_rows[-1] if val_rows else None
    fin = [(s, v) for s, v in val_rows if finite(v)]
    rec["n_val_finite"] = len(fin)
    rec["val_has_nan"] = any(not finite(v) for _, v in val_rows)
    if fin:
        bs, bv = min(fin, key=lambda t: t[1])
        rec["best_val"] = float(bv)
        rec["best_step"] = int(bs)
    else:
        rec["best_val"] = None
        rec["best_step"] = None
    rec["final_val"] = float(val_rows[-1][1]) if val_rows else None
    rec["final_step"] = int(val_rows[-1][0]) if val_rows else None
    rec["expected_val_points"] = spec["steps"] // 1000

    loss_rows = read_csv_rows(os.path.join(d, "loss.csv"))
    rec["n_train_points"] = len(loss_rows)
    rec["loss_first"] = loss_rows[0] if loss_rows else None
    rec["loss_last"] = loss_rows[-1] if loss_rows else None
    rec["train_has_nan"] = any(not finite(v) for _, v in loss_rows)
    window = loss_rows[-200:]
    fl = [v for _, v in window if finite(v)]
    rec["train_window"] = len(window)
    rec["train_last200"] = float(np.mean(fl)) if fl else None
    rec["expected_train_points"] = spec["steps"]

    # model_best metadata
    mb = os.path.join(d, "model_best.pt")
    rec["model_best_meta"] = None
    if os.path.exists(mb):
        try:
            import torch
            z = torch.load(mb, map_location="cpu", weights_only=False, mmap=True)
            rec["model_best_meta"] = {"best_val": z.get("best_val"), "best_step": z.get("best_step"),
                                      "steps_done": z.get("steps_done"),
                                      "params": {k: z.get("args", {}).get(k) for k in
                                                 ("steps", "val_every", "seed", "width", "depth", "heads",
                                                  "batch", "lr", "text_dropout", "ema_decay", "ema_every",
                                                  "v2_pos", "v2_op_mode", "v2_geo_cap")}}
        except Exception as e:
            rec["model_best_meta"] = {"error": f"{type(e).__name__}: {e}"}

    # console RESULT line
    text = read_text_auto(os.path.join(d, "train_console.log"))
    results = [ln.strip() for ln in text.splitlines() if ln.strip().startswith("RESULT:")]
    rec["result"] = results[-1] if results else None

    # flags
    rec["budget_truncated"] = bool(rec["best_step"] is not None and rec["best_step"] == spec["steps"])
    rec["val_still_decreasing_at_end"] = bool(rec["best_step"] is not None and rec["final_step"] == spec["steps"]
                                              and rec["best_step"] == rec["final_step"])
    rec["collapse"] = bool((rec["train_last200"] is not None and rec["train_last200"] > 1.9)
                           or rec["val_has_nan"]
                           or (rec["train_has_nan"] and rec["train_last200"] is None))
    reasons = []
    if rec["train_last200"] is not None and rec["train_last200"] > 1.9:
        reasons.append(f"末200 train loss {rec['train_last200']:.4f} > 1.9")
    if rec["val_has_nan"]:
        reasons.append("val_loss 有 NaN/inf")
    rec["collapse_reasons"] = reasons
    # 与 qwen15k_report.py 一致：collapse 或 best_val > 1.9（且 loss.csv 已完整）
    degenerate_reasons = list(reasons)
    if (rec["n_train_points"] == spec["steps"] and rec["best_val"] is not None
            and rec["best_val"] > 1.9):
        degenerate_reasons.append(f"best_val {rec['best_val']:.4f} > 1.9")
    rec["degenerate"] = bool(degenerate_reasons)
    rec["degenerate_reasons"] = degenerate_reasons

    # config vs spec
    mism = []
    for k in ("arm", "v2_pos", "v2_op_mode", "v2_geo_cap", "width"):
        if k in cfg and cfg[k] != spec[k]:
            mism.append(f"{k}: console={cfg[k]!r} expected={spec[k]!r}")
    if "steps" in (rec["model_best_meta"] or {}).get("params", {}):
        p = rec["model_best_meta"]["params"]
        if p.get("steps") != spec["steps"]:
            mism.append(f"args.steps={p.get('steps')} expected={spec['steps']}")
        if p.get("seed") != 0:
            mism.append(f"args.seed={p.get('seed')} expected=0")
        for k in ("width", "depth", "heads", "batch", "lr", "text_dropout", "ema_decay", "ema_every"):
            exp = {"width": spec["width"], "depth": 12, "heads": 8, "batch": 32, "lr": 1e-4,
                   "text_dropout": 0.1, "ema_decay": 0.999, "ema_every": 10}[k]
            if p.get(k) != exp:
                mism.append(f"args.{k}={p.get(k)!r} expected={exp!r}")
    rec["config_mismatches"] = mism

    # completeness
    problems = []
    if not rec["dir_exists"]:
        problems.append("run 目录不存在")
    if not rec["files"]["train_console.log"]:
        problems.append("train_console.log 缺失")
    if not rec["files"]["val_loss.csv"]:
        problems.append("val_loss.csv 缺失")
    if not rec["files"]["loss.csv"]:
        problems.append("loss.csv 缺失")
    if not rec["files"]["model.pt"]:
        problems.append("model.pt 缺失")
    if rec["n_val_points"] != rec["expected_val_points"]:
        problems.append(f"val 点数 {rec['n_val_points']}/{rec['expected_val_points']}")
    if rec["n_train_points"] != rec["expected_train_points"]:
        problems.append(f"loss.csv 行数 {rec['n_train_points']}/{rec['expected_train_points']}")
    if rec["result"] != "RESULT: OK":
        problems.append(f"console {rec['result']!r}")
    if mism:
        problems.append("配置不符")
    rec["problems"] = problems
    rec["complete"] = len(problems) == 0
    return rec


def compare_summary(records):
    path = os.path.join(ROOT, "report", "summary.json")
    out = {"path": path, "exists": os.path.exists(path)}
    if not os.path.exists(path):
        return out
    try:
        d = json.load(open(path, encoding="utf-8"))
    except Exception as e:
        out["load_error"] = f"{type(e).__name__}: {e}"
        return out
    out["generated_at"] = d.get("generated_at")
    out["warnings"] = d.get("warnings")
    out["groups"] = d.get("groups")
    mismatches = []
    for name, rec in records.items():
        sr = d.get("runs", {}).get(name)
        if sr is None:
            mismatches.append({"run": name, "field": "missing", "audit": None, "summary": None})
            continue
        pairs = [("status", "ok" if rec["complete"] else "pending", sr.get("status")),
                 ("best_val", rec["best_val"], sr.get("best_val")),
                 ("best_step", rec["best_step"], sr.get("best_step")),
                 ("final_val", rec["final_val"], sr.get("final_val")),
                 ("n_val_points", rec["n_val_points"], sr.get("n_val_points")),
                 ("n_train_points", rec["n_train_points"], sr.get("n_train_points")),
                 ("train_last200", rec["train_last200"], sr.get("train_last200")),
                 ("collapse", bool(rec["collapse"]), sr.get("collapse")),
                 ("degenerate", bool(rec["degenerate"]), sr.get("degenerate"))]
        for field, a, b in pairs:
            if isinstance(a, float) and isinstance(b, (int, float)):
                if abs(a - b) > 2e-5:
                    mismatches.append({"run": name, "field": field, "audit": a, "summary": b})
            elif a != b:
                mismatches.append({"run": name, "field": field, "audit": a, "summary": b})
        # collapse flag
        if bool(rec["collapse"]) != bool(sr.get("collapse")):
            mismatches.append({"run": name, "field": "collapse", "audit": rec["collapse"], "summary": sr.get("collapse")})
    out["record_mismatches"] = mismatches
    out["n_mismatches"] = len(mismatches)
    # stale check: report generated_at vs latest model.pt mtime
    latest = None
    for name in records:
        p = os.path.join(ROOT, name, "model.pt")
        if os.path.exists(p):
            latest = max(latest or 0, os.path.getmtime(p))
    if latest:
        out["latest_model_pt_mtime"] = datetime.fromtimestamp(latest).isoformat(timespec="seconds")
    out["stale_possible"] = bool(out.get("generated_at") and latest and
                                 datetime.fromisoformat(out["generated_at"]).timestamp() < latest)
    return out


def main():
    specs = parse_queue_specs()
    ext_path = r"D:\Pi\scripts\_qwen15k_ext20_queue.ps1"
    if os.path.exists(ext_path):
        specs += parse_queue_specs(ext_path)
    records = {s["name"]: analyze_run(s) for s in specs}
    summary = compare_summary(records)
    result = {
        "audited_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "n_runs": len(records),
        "n_complete": sum(1 for r in records.values() if r["complete"]),
        "n_collapse": sum(1 for r in records.values() if r["collapse"]),
        "n_degenerate": sum(1 for r in records.values() if r["degenerate"]),
        "n_budget_truncated": sum(1 for r in records.values() if r["budget_truncated"]),
        "runs": records,
        "summary_report": summary,
    }
    txt = json.dumps(result, ensure_ascii=False, indent=1, default=str)
    print(txt)
    os.makedirs(AUDIT, exist_ok=True)
    with open(os.path.join(AUDIT, "final_audit_check.out.json"), "w", encoding="utf-8") as f:
        f.write(txt + "\n")
    with open(os.path.join(AUDIT, "final_audit_check.out.txt"), "w", encoding="utf-8") as f:
        f.write(txt + "\n")


if __name__ == "__main__":
    main()
