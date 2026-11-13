"""汇总 runs/_phase0 下各 run 的 val 曲线与最佳点。"""
from __future__ import annotations
import glob, json, os
import numpy as np

ROOT = r"D:\Pi\runs\_phase0"
rows = []
for d in sorted(glob.glob(os.path.join(ROOT, "*"))):
    if not os.path.isdir(d):
        continue
    name = os.path.basename(d)
    vp = os.path.join(d, "val_loss.csv")
    lp = os.path.join(d, "loss.csv")
    rec = {"run": name}
    if os.path.exists(vp):
        v = np.loadtxt(vp, delimiter=",", skiprows=1)
        if v.ndim == 2 and len(v):
            rec["best_val"] = float(v[:, 1].min()); rec["best_step"] = int(v[v[:, 1].argmin(), 0])
            rec["final_val"] = float(v[-1, 1]); rec["n_val_points"] = len(v)
    if os.path.exists(lp):
        l = np.loadtxt(lp, delimiter=",", skiprows=1)
        if l.ndim == 2 and len(l):
            rec["final_train_win200"] = float(l[-200:, 1].mean()) if len(l) >= 200 else float(l[:, 1].mean())
    mp = os.path.join(d, "model.pt")
    if os.path.exists(mp):
        try:
            ck = json.load(open(os.path.join(d, "args.json"), encoding="utf-8")) if os.path.exists(os.path.join(d, "args.json")) else None
        except Exception:
            ck = None
    if "best_val" in rec or "final_train_win200" in rec:
        rows.append(rec)

print("| run | best_val ↓ | best_step | final_val | final_train(200) |")
print("|---|---|---|---|---|")
for r in rows:
    print("| %s | %s | %s | %s | %s |" % (
        r["run"],
        f"{r['best_val']:.4f}" if "best_val" in r else "-",
        r.get("best_step", "-"),
        f"{r['final_val']:.4f}" if "final_val" in r else "-",
        f"{r['final_train_win200']:.4f}" if "final_train_win200" in r else "-"))
if not rows:
    print("(no runs yet)")
