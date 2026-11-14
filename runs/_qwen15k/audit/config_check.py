# -*- coding: utf-8 -*-
"""静态核对 _qwen15k_queue.ps1 的 run 定义与共同超参（只读）。"""
import itertools
import json
import re

Q = r"D:\Pi\scripts\_qwen15k_queue.ps1"
s = open(Q, encoding="utf-8").read()

common_block = re.search(r"\$common = @\((.*?)\n\)", s, re.S).group(1)
tokens = re.findall(r'"([^"]+)"', common_block)
common = {}
i = 0
while i < len(tokens):
    if tokens[i].startswith("--"):
        if i + 1 < len(tokens) and not tokens[i + 1].startswith("--"):
            common[tokens[i]] = tokens[i + 1]
            i += 2
        else:
            common[tokens[i]] = "<flag>"
            i += 1
    else:
        i += 1
print("## common")
print(json.dumps(common, ensure_ascii=False, indent=1))

runs = []
pat = re.compile(r'@\{\s*name\s*=\s*"([^"]+)"\s*;\s*arm\s*=\s*"([^"]+)"\s*;\s*steps\s*=\s*(\d+)\s*;\s*maxh\s*=\s*"([^"]+)"\s*;\s*extra\s*=\s*@\((.*?)\)\s*\}', re.S)
for m in pat.finditer(s):
    name, arm, steps, maxh, extra_s = m.groups()
    extra = re.findall(r'"([^"]+)"', extra_s)
    runs.append({"name": name, "arm": arm, "steps": int(steps), "maxh": maxh, "extra": extra})
print("## runs_n")
print(len(runs))
print("## runs")
print(json.dumps(runs, ensure_ascii=False, indent=1))

abl = [r for r in runs if r["name"].startswith("abl_")]
combo = set()
issues = []
for r in abl:
    m = re.fullmatch(r"abl_p([01])_o([01])_g([01])", r["name"])
    if not m:
        issues.append(f"bad name {r['name']}")
        continue
    p, o, g = m.groups()
    combo.add((p, o, g))
    ex = r["extra"]
    pos_flag = ("--v2_pos" in ex and "fourier" in ex)
    op_flag = ("--v2_op_mode" in ex and "bounded" in ex)
    geo_flag = "--v2_geo_cap" in ex
    if pos_flag != (p == "1"):
        issues.append(f"{r['name']}: pos flag mismatch {ex}")
    if op_flag != (o == "1"):
        issues.append(f"{r['name']}: op flag mismatch {ex}")
    if geo_flag != (g == "1"):
        issues.append(f"{r['name']}: geo flag mismatch {ex}")
    if r["arm"] != "pi_v2a" or r["steps"] != 10000:
        issues.append(f"{r['name']}: arm/steps {r['arm']}/{r['steps']}")
allcombos = set(itertools.product("01", "01", "01"))
print("## ablation")
print(json.dumps({
    "n_runs": len(abl),
    "combos": sorted("".join(c) for c in combo),
    "missing_combos": sorted("".join(c) for c in allcombos - combo),
    "extra_combos": sorted("".join(c) for c in combo - allcombos),
    "flag_issues": issues,
}, ensure_ascii=False, indent=1))

scan = [r for r in runs if r["name"].startswith("scan_")]
scan_res = []
for r in scan:
    scan_res.append({"name": r["name"], "arm": r["arm"], "steps": r["steps"], "extra": r["extra"],
                     "width_576": ("--width" in r["extra"] and "576" in r["extra"]),
                     "bounded": ("--v2_op_mode" in r["extra"] and "bounded" in r["extra"])})
print("## scan")
print(json.dumps(scan_res, ensure_ascii=False, indent=1))

# expected common values vs design
design = {"--batch": "32", "--lr": "1e-4", "--depth": "12", "--heads": "8", "--width": "560",
          "--text_dropout": "0.1", "--val_every": "1000", "--val_batch": "32",
          "--ema_decay": "0.999", "--ema_every": "10", "--seed": "$Seed",
          "--data": "runs\\real\\qwen15k\\latents.npy",
          "--split_json": "runs\\real\\qwen15k\\split_v2.json",
          "--text_npz": "runs\\real\\qwen15k\\text_emb.npz"}
mismatch = {k: [v, common.get(k)] for k, v in design.items() if common.get(k) != v}
print("## common_mismatch_vs_design")
print(json.dumps({"mismatch": mismatch, "save_best_present": common.get("--save_best") == "<flag>"}, ensure_ascii=False, indent=1))
