"""独立核验补完清单结果：直接从各 eval.json / summary.json 重算，不依赖 p3 汇总。"""
import json, os
import numpy as np

ROOT = r"D:\Pi"
P2 = os.path.join(ROOT, "runs", "p2")
PREP = os.path.join(ROOT, "data", "prepared")
lab = np.load(os.path.join(PREP, "mo2_test_heldout_labels.npy"))


def hits_preds(preds):
    return ((np.asarray(preds["left_hue"]) == lab[:, 0]) & (np.asarray(preds["left_shape"]) == lab[:, 1])
            & (np.asarray(preds["right_hue"]) == lab[:, 2]) & (np.asarray(preds["right_shape"]) == lab[:, 3]))


def pi_arm(folder):
    p = os.path.join(P2, "pi_eval", folder, "eval.json")
    d = json.load(open(p, encoding="utf-8"))
    hs = np.array([hits_preds(s["preds"]) for s in d["per_seed"]["heldout"]])
    g1 = float(np.mean([s["both_acc"] for s in d["per_seed"]["seen"]]))
    return float(hs.mean()), g1, hs.shape[0], d["meta"].get("cfg_scale"), d["meta"].get("steps")


def ae_arm(summary):
    d = json.load(open(summary, encoding="utf-8"))
    rows = d.get("runs", [])
    out = []
    for r in rows:
        h = np.array(r["G2_hits"])
        out.append((r["arm"], float(h.mean()), float(r["G1_both"]), h.shape[0]))
    return out, d.get("meta", {})


print("=== π B0 (pi_eval/s0..s4) ===")
pi_runs = []
for f in sorted(os.listdir(os.path.join(P2, "pi_eval"))):
    if not os.path.isdir(os.path.join(P2, "pi_eval", f)):
        continue
    g2, g1, ns, cfg, steps = pi_arm(f)
    pi_runs.append(g2)
    print(f"  {f}: G2={g2:.4f} G1={g1:.3f} n_g2_seed={ns} cfg={cfg} steps={steps}")
print(f"  -> π mean={np.mean(pi_runs):.4f} range=[{min(pi_runs):.4f},{max(pi_runs):.4f}] n={len(pi_runs)}")

for name, summ in [("B2-64", "b2_64_eval"), ("B2-32f", "b2_32f_eval"), ("T-VAE", "tvae_eval"), ("T-1D", "t1d_eval")]:
    print(f"\n=== {name} ({summ}) ===")
    rows, meta = ae_arm(os.path.join(P2, summ, "summary.json"))
    g2s = [x[1] for x in rows]
    for arm, g2, g1, ns in rows:
        print(f"  {arm}: G2={g2:.4f} G1={g1:.3f} n_g2_seed={ns}")
    print(f"  -> mean={np.mean(g2s):.4f} range=[{min(g2s):.4f},{max(g2s):.4f}] n={len(g2s)}  AE={meta.get('ae')}")

print("\n=== AE roundtrip (counter shape) ===")
for nm in ["old_t64", "old_t32", "patch32_ap", "wide32", "tvae", "t1d"]:
    p = os.path.join(P2, f"{nm}_roundtrip.json")
    if os.path.exists(p):
        d = json.load(open(p, encoding="utf-8"))
        print(f"  {nm}: {json.dumps(d, ensure_ascii=False)[:240]}")

print("\n=== task2 (second task) ===")
for t in ["eval_ss2_s0", "eval_hs2_s0"]:
    p = os.path.join(ROOT, "runs", "task2", t, "eval.json")
    if os.path.exists(p):
        d = json.load(open(p, encoding="utf-8"))
        s = d.get("summary", {})
        gates = d.get("gates", {})
        print(f"  {t}: G1={s.get('G1_both')} G2={s.get('G2_both')} gates={json.dumps(gates, ensure_ascii=False)}")
