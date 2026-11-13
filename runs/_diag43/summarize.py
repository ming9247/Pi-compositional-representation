import json, glob
import numpy as np

rows = [json.load(open(f, encoding="utf-8")) for f in sorted(glob.glob(r"D:\Pi\runs\_diag43\arm_*.json"))]
print("%-10s %6s %8s" % ("run", "width", "pval"))
for r in rows:
    print("%-10s %6d %8.3f" % (r["arm"], r["width"], r["protocol_val_80k"]))
print("\nval/t")
for r in rows:
    print("%-10s %s" % (r["arm"], np.round(r["val_per_t"], 3).tolist()))
print("\ntrain/t")
for r in rows:
    print("%-10s %s" % (r["arm"], np.round(r["train_per_t"], 3).tolist()))
print("\ngeo")
for r in rows:
    if "geo" in r:
        print("%-10s %s" % (r["arm"], {k: round(v, 3) for k, v in r["geo"].items()}))
print("\noperator")
for r in rows:
    if "operator" in r:
        print("%-10s %s" % (r["arm"], {k: round(v, 3) for k, v in r["operator"].items()}))
