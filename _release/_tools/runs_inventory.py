# -*- coding: utf-8 -*-
import os, io, fnmatch
ROOT = r"D:\Pi"
RUNS = os.path.join(ROOT, "runs")

TEMP_PAT = ["*_smoke*", "*smoke_*", "*_preview*", "*_r_probe*", "*_preflight*",
            "*_probe*", "*_scratch*", "*_tmp*", "*_bench*", "*_diag*", "test_*", "*_test",
            "_exitcode_test*", "*_report_smoke*", "_eval_all_smoke", "_early*", "*_early*"]

def dirsize(p):
    tot = 0; n = 0
    for dp, dn, fn in os.walk(p):
        for f in fn:
            try:
                tot += os.path.getsize(os.path.join(dp, f)); n += 1
            except OSError:
                pass
    return tot, n

rows = []
# top-level dirs under runs and their subdirs (all depths), record each dir with size
for dp, dn, fn in os.walk(RUNS):
    rel = os.path.relpath(dp, RUNS)
    if rel == ".":
        continue
    # only record dirs that contain files directly OR any
    tot, n = dirsize(dp)
    if n == 0:
        continue
    name = os.path.basename(dp)
    temp = any(fnmatch.fnmatch(name.lower(), p.lower()) for p in TEMP_PAT)
    depth = rel.count(os.sep) + 1
    rows.append((tot, n, depth, temp, rel))

# print only depth<=2 to keep readable, plus any temp dir any depth
out = io.open(os.path.join(ROOT, "_release", "_tools", "runs_dirs_inventory.tsv"), "w", encoding="utf-8", newline="\n")
out.write("MB\tfiles\tdepth\ttemp\trelpath\n")
allrows = sorted(rows, key=lambda r: -r[0])
for tot, n, depth, temp, rel in allrows:
    out.write("%.1f\t%d\t%d\t%s\t%s\n" % (tot/1048576.0, n, depth, "TEMP" if temp else "", rel))
out.close()

# console summary: depth<=2 and size>50MB, and all TEMP dirs >10MB
print("=== TOP DIRS (depth<=2, >50MB) ===")
for tot, n, depth, temp, rel in allrows:
    if depth <= 2 and tot > 50*1048576:
        print("%9.1f MB  %5d f  %-6s %s" % (tot/1048576.0, n, "TEMP" if temp else "", rel))
print("\n=== TEMP dirs >10MB (any depth) ===")
for tot, n, depth, temp, rel in allrows:
    if temp and tot > 10*1048576:
        print("%9.1f MB  %5d f  d%d  %s" % (tot/1048576.0, n, depth, rel))
print("\nwritten inventory tsv")
