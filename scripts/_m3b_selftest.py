"""自检 m3b_aggregate_blind：把 π 的票造成假 DiT 导出，Δ 应为 0。"""
import json, os, sys
sys.path.insert(0, r"D:\Pi")
sys.path.insert(0, r"D:\Pi\scripts")
import importlib.util
spec = importlib.util.spec_from_file_location("agg", r"D:\Pi\scripts\m3b_aggregate_blind.py")
agg = importlib.util.module_from_spec(spec); spec.loader.exec_module(agg)

pi_path = r"D:\Pi\runs\m3\cloud\blind\human_review_5raters.json"
d_pi, revs, mat, per_img = agg.load_pi(pi_path)
os.makedirs(r"D:\Pi\runs\m3b\_selftest", exist_ok=True)
specs = []
for r in revs:
    ans = []
    for c in range(16):
        y = bool(mat[r][c])
        # 4 seeds: if caption yes, seed0 yes else all no
        for s in range(4):
            ans.append({"cap_idx": c, "seed": s, "yes": (y and s == 0)})
    p = rf"D:\Pi\runs\m3b\_selftest\{r}.json"
    json.dump({"reviewer": r, "answers": ans}, open(p, "w", encoding="utf-8"), ensure_ascii=False)
    specs.append(f"{r}={p}")

sys.argv = ["x", "--pi", pi_path, "--dit", *specs, "--out", r"D:\Pi\runs\m3b\_selftest\out.json", "--boot", "1000"]
agg.main()
