import json, os, sys
sys.path.insert(0, r"D:\Pi\scripts")
import importlib.util
def load(name, path):
    s = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
agg = load("aggc", r"D:\Pi\scripts\m3b_aggregate_combined.py")
pi_path = r"D:\Pi\runs\m3\cloud\blind\human_review_5raters.json"
pi_revs, pi_mat = agg.load_pi(pi_path)
outdir = r"D:\Pi\runs\m3b\_selftest_combined"; os.makedirs(outdir, exist_ok=True)
specs = []
for r in pi_revs:
    ans = []
    for arm in ["dit_D1", "dit_D2"]:
        for c in range(16):
            y = bool(pi_mat[r][c])
            for s in range(4):
                ans.append({"arm": arm, "cap_idx": c, "seed": s, "yes": (y and s == 0)})
    p = os.path.join(outdir, f"{r}.json")
    json.dump({"reviewer": r, "answers": ans}, open(p, "w", encoding="utf-8"), ensure_ascii=False)
    specs.append(f"{r}={p}")
sys.argv = ["x", "--pi", pi_path]
for sp in specs:
    sys.argv += ["--rev", sp]
sys.argv += ["--out", os.path.join(outdir, "out.json")]
agg.main()
