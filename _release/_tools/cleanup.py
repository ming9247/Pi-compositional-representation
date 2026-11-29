# -*- coding: utf-8 -*-
"""Version close-out cleanup (BALANCED mode).
- delete redundant qwen_image tar, .cache, crash_dumps, root temp files
- delete disposable smoke/bench/probe/diag/preview temp dirs under runs/
- per-run checkpoint trim: keep model_best.pt; drop ckpt.pt + model.pt duplicates
Usage: python cleanup.py dry | apply
"""
import os, io, sys, shutil, fnmatch

ROOT = r"D:\Pi"
RUNS = os.path.join(ROOT, "runs")

# ---------- explicit whole-path deletions ----------
EXPLICIT_DIRS = [
    os.path.join(ROOT, "data", "qwen_image", "tars"),   # 20GB redundant tar (images already extracted)
    os.path.join(ROOT, ".cache"),                        # 4GB model caches, re-downloadable
    os.path.join(ROOT, "crash_dumps"),                   # 4.6MB dmp
]
EXPLICIT_FILES = [
    os.path.join(ROOT, f) for f in [
        "planA_admin_check.log", "planA_admin_check.ps1", "planA_admin_check_sfc.log",
        "planA_系统驱动自检报告.md", "wer_all_buckets.txt", "wer_d1_report.txt",
        "_read_wer.ps1", "_read_wer_all.ps1",
    ]
]

# ---------- temp dir detection under runs ----------
KEEP_TOP = {"_qwen15k", "_phase0", "_full", "_review47"}
TOKENS = ["smoke", "_probe", "_r_probe", "_preview", "_preflight", "_diag", "_scratch", "_tmp"]
PREFIX = ("_bench", "test_", "_exitcode")

def is_temp_dir(rel, name):
    bn = name.lower()
    top = rel.split(os.sep)[0]
    if top == "controlled_bench":
        # only its smoke subdir is temp
        return "smoke" in bn
    if rel in KEEP_TOP:
        return False
    for k in KEEP_TOP:
        if rel.startswith(k + os.sep):
            # inside kept real dirs: only genuine smoke/scratch dirs, never probes/reviews
            return ("smoke" in bn) or ("_scratch" in bn)
    if any(t in bn for t in TOKENS):
        return True
    if bn.startswith(PREFIX):
        return True
    if bn == "smoke":
        return True
    return False

def walk_dirs_sizes():
    res = []
    for dp, dn, fn in os.walk(RUNS):
        rel = os.path.relpath(dp, RUNS)
        if rel == ".":
            continue
        tot = 0; n = 0
        for f in fn:
            try:
                tot += os.path.getsize(os.path.join(dp, f)); n += 1
            except OSError:
                pass
        res.append((rel, os.path.basename(dp), tot, n))
    return res

def recursive_size(p):
    tot = 0; n = 0
    for dp, dn, fn in os.walk(p):
        for f in fn:
            try:
                tot += os.path.getsize(os.path.join(dp, f)); n += 1
            except OSError:
                pass
    return tot, n

def collect_temp_dirs():
    dirs = walk_dirs_sizes()
    flagged = [(rel, tot, n) for rel, name, tot, n in dirs if is_temp_dir(rel, name)]
    # drop descendants of flagged dirs (avoid double delete/count)
    flagged.sort(key=lambda x: x[0])
    chosen = []
    for rel, tot, n in flagged:
        if any(rel == c[0] or rel.startswith(c[0] + os.sep) for c in chosen):
            continue
        rt, rn = recursive_size(os.path.join(RUNS, rel))
        chosen.append((rel, rt, rn))
    return chosen

def collect_ckpt_trim(ignore_prefixes):
    """Return list of (path, size) checkpoint files to delete."""
    dels = []
    for dp, dn, fn in os.walk(RUNS):
        relp = os.path.relpath(dp, RUNS)
        if any(relp == p or relp.startswith(p + os.sep) for p in ignore_prefixes):
            continue
        fset = set(fn)
        have_best = "model_best.pt" in fset
        have_model = "model.pt" in fset
        targets = []
        if have_best:
            if "ckpt.pt" in fset: targets.append("ckpt.pt")
            if "model.pt" in fset: targets.append("model.pt")
        elif have_model:
            if "ckpt.pt" in fset: targets.append("ckpt.pt")
        # else only ckpt.pt -> keep (only copy)
        for t in targets:
            fp = os.path.join(dp, t)
            try:
                dels.append((os.path.relpath(fp, ROOT), os.path.getsize(fp)))
            except OSError:
                pass
    return dels

def size_of_path(p):
    if os.path.isdir(p):
        t = 0
        for dp, dn, fn in os.walk(p):
            for f in fn:
                try: t += os.path.getsize(os.path.join(dp, f))
                except OSError: pass
        return t
    try:
        return os.path.getsize(p)
    except OSError:
        return 0

def do(dry=True):
    temp_dirs = collect_temp_dirs()
    temp_prefixes = [r for r, _, _ in temp_dirs]
    ckpt = collect_ckpt_trim(temp_prefixes)

    explicit = []
    for p in EXPLICIT_DIRS + EXPLICIT_FILES:
        if os.path.exists(p):
            explicit.append((os.path.relpath(p, ROOT), size_of_path(p), "DIR" if os.path.isdir(p) else "FILE"))

    tot_temp = sum(t for _, t, _ in temp_dirs)
    tot_ckpt = sum(s for _, s in ckpt)
    tot_exp = sum(s for _, s, _ in explicit)
    grand = tot_temp + tot_ckpt + tot_exp

    print("=== EXPLICIT (tar/cache/crash/root tmp) ===")
    for rel, s, k in explicit:
        print("  %10.1f MB %-4s %s" % (s/1048576.0, k, rel))
    print("  subtotal: %.1f MB" % (tot_exp/1048576.0))
    print("=== TEMP DIRS under runs (%d dirs) ===" % len(temp_dirs))
    for rel, s, n in sorted(temp_dirs, key=lambda x:-x[1]):
        print("  %10.1f MB  %5d f  runs/%s" % (s/1048576.0, n, rel))
    print("  subtotal: %.1f MB" % (tot_temp/1048576.0))
    print("=== CHECKPOINT TRIM (ckpt.pt/model.pt duplicates; %d files) ===" % len(ckpt))
    from collections import defaultdict
    bytop = defaultdict(lambda:[0,0])
    for rel, s in ckpt:
        top = rel.split(os.sep)[1] if rel.count(os.sep)>=1 else rel
        bytop[top][0]+=1; bytop[top][1]+=s
    for top,(c,s) in sorted(bytop.items(), key=lambda x:-x[1][1]):
        print("  %10.1f MB  %3d files  runs/%s" % (s/1048576.0, c, top))
    print("  subtotal: %.1f MB" % (tot_ckpt/1048576.0))
    print("=== GRAND TOTAL reclaimable: %.1f MB (%.2f GB) ===" % (grand/1048576.0, grand/1073741824.0))

    # write proposed manifest
    mp = os.path.join(ROOT, "_release", "_tools", "cleanup_plan.tsv")
    with io.open(mp, "w", encoding="utf-8", newline="\n") as f:
        f.write("category\tMB\tkind\trelpath\n")
        for rel, s, k in explicit:
            f.write("explicit\t%.2f\t%s\t%s\n" % (s/1048576.0, k, rel))
        for rel, s, n in temp_dirs:
            f.write("tempdir\t%.2f\tdir\truns\\%s\n" % (s/1048576.0, rel))
        for rel, s in ckpt:
            f.write("ckpt\t%.2f\tfile\t%s\n" % (s/1048576.0, rel))
    print("plan written:", mp)

    if not dry:
        audit = io.open(os.path.join(ROOT, "_release", "cleanup_manifest.tsv"), "w", encoding="utf-8", newline="\n")
        audit.write("category\tMB\trelpath\n")
        removed=0; freed=0
        def rec(cat, rel, s):
            nonlocal removed, freed
            audit.write("%s\t%.2f\t%s\n" % (cat, s/1048576.0, rel))
            removed += 1
            freed += s
        for rel, s, k in explicit:
            p = os.path.join(ROOT, rel)
            try:
                if k == "DIR": shutil.rmtree(p)
                else: os.remove(p)
                rec("explicit", rel, s)
            except Exception as e:
                print("ERR explicit", rel, e)
        for rel, s, n in temp_dirs:
            p = os.path.join(RUNS, rel)
            try:
                shutil.rmtree(p); rec("tempdir", "runs\\"+rel, s)
            except Exception as e:
                print("ERR tempdir", rel, e)
        for rel, s in ckpt:
            p = os.path.join(ROOT, rel)
            try:
                os.remove(p); rec("ckpt", rel, s)
            except Exception as e:
                print("ERR ckpt", rel, e)
        audit.close()
        print("APPLIED: removed %d entries, freed %.1f MB (%.2f GB)" % (removed, freed/1048576.0, freed/1073741824.0))

if __name__ == "__main__":
    do(dry=(sys.argv[1:] != ["apply"]))
