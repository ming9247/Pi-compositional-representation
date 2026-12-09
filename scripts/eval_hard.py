"""mo2h（变布局+干扰物）生成器评测：HardJudge + 变布局。

用法：
  & D:\Pi\.venv\Scripts\python.exe scripts\eval_hard.py --prefix mo2h ^
      --arms runs\ec_hard\mask\gen runs\ec_hard\lumnorm\gen --outdir runs\ec_hard\eval
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, r"D:\Pi")
from pi.data.multiobject import render_text_mo  # noqa: E402
from pi.data.multiobject_hard import HardJudge  # noqa: E402
from pi.utils.common import device, set_seed  # noqa: E402
from scripts.eval_v4 import load_gen, sample_z, decode  # noqa: E402

PREP = r"D:\Pi\data\prepared"


def gen_all(gen, labels, seeds, steps, cfg):
    texts = [render_text_mo(lab, 0.0, None) for lab in labels]
    dev = next(gen["model"].parameters()).device
    out = []
    with torch.no_grad():
        for s in seeds:
            z = sample_z(gen["model"], gen["vocab"], texts, gen["mu_s"], gen["sd_s"],
                         dev, steps=steps, cfg_scale=cfg, seed=int(s))
            out.append(decode(gen, z))
    return np.stack(out, 0)          # (S,n,res,res,3)


def decomp_2obj(sc_list, ho_lab, which):
    can = {}
    from pi.data.multiobject_v2 import canonical_pairs
    for h, s in canonical_pairs(2):
        can.setdefault(h, set()).add(s)
    hue_ok = shape_ok = both = snap = n = 0
    for sc in sc_list:
        pr = sc["preds"]
        for i in range(len(ho_lab)):
            lab = ho_lab[i]; j = int(which[i])
            if j == 0:
                th, ts = lab[0], lab[1]; ph, ps = pr["left_hue"][i], pr["left_shape"][i]
            else:
                th, ts = lab[2], lab[3]; ph, ps = pr["right_hue"][i], pr["right_shape"][i]
            ho = ph == th; so = ps == ts
            hue_ok += int(ho); shape_ok += int(so); both += int(ho and so); n += 1
            if ho and not so and int(ps) in can.get(int(th), set()):
                snap += 1
    f = lambda a, b: float(a / b) if b else float("nan")
    return {"n": n, "hue_acc": f(hue_ok, n), "shape_acc": f(shape_ok, n), "paired_acc": f(both, n),
            "snap": f(snap, max(hue_ok - both, 1))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", default="mo2h")
    ap.add_argument("--arms", nargs="+", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--res", type=int, default=64)
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--cfg", type=float, default=3.0)
    ap.add_argument("--seeds_g1", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--seeds_g2", nargs="+", type=int, default=[0, 1, 2, 3, 4, 5, 6, 7, 8, 9])
    args = ap.parse_args()
    set_seed(0); dev = device(); os.makedirs(args.outdir, exist_ok=True)
    p = args.prefix
    seen_imgs = np.load(os.path.join(PREP, f"{p}_test_seen_imgs.npy"))
    seen_lab = np.load(os.path.join(PREP, f"{p}_test_seen_labels.npy"))
    ho_imgs = np.load(os.path.join(PREP, f"{p}_test_heldout_imgs.npy"))
    ho_lab = np.load(os.path.join(PREP, f"{p}_test_heldout_labels.npy"))
    which = np.load(os.path.join(PREP, f"{p}_test_heldout_which.npy"))
    meta_seen = json.load(open(os.path.join(PREP, f"{p}_meta_test_seen.json")))
    meta_ho = json.load(open(os.path.join(PREP, f"{p}_meta_test_heldout.json")))

    judge_seen = HardJudge(meta_seen, res=args.res)
    judge_ho = HardJudge(meta_ho, res=args.res)
    cal = judge_seen.score(seen_imgs, seen_lab)
    print(f"[judge校准] GT seen both_acc={cal['both_acc']:.4f}")

    summary = {"runs": []}
    for arm in args.arms:
        gp = os.path.join(arm, "gen.pt")
        if not os.path.exists(gp):
            print("SKIP", gp); continue
        name = os.path.basename(arm.rstrip("\\/"))
        if name in ("gen", "tok", ""):
            name = os.path.basename(os.path.dirname(arm.rstrip("\\/")))
        print(f"\n===== {name} =====")
        gen = load_gen(gp, dev)
        g1 = gen_all(gen, seen_lab, args.seeds_g1, args.steps, args.cfg)
        g2 = gen_all(gen, ho_lab, args.seeds_g2, args.steps, args.cfg)
        sc1 = [judge_seen.score(g1[s], seen_lab) for s in range(g1.shape[0])]
        sc2 = [judge_ho.score(g2[s], ho_lab) for s in range(g2.shape[0])]
        G1 = float(np.mean([s["both_acc"] for s in sc1]))
        G2 = float(np.mean([s["both_acc"] for s in sc2]))
        d = decomp_2obj(sc2, ho_lab, which)
        row = {"arm": name, "kind": gen["kind"], "G1": G1, "G2": G2, "decomp": d,
               "per_seed_g2": [float(s["both_acc"]) for s in sc2]}
        print(f"  G1={G1:.3f} G2={G2:.3f} counter(hue={d['hue_acc']:.3f} shape={d['shape_acc']:.3f} snap={d['snap']:.2f})")
        json.dump(row, open(os.path.join(args.outdir, f"{name}_eval.json"), "w"), ensure_ascii=False, indent=2)
        summary["runs"].append(row)
        del gen
        if torch.cuda.is_available(): torch.cuda.empty_cache()
    json.dump(summary, open(os.path.join(args.outdir, "summary.json"), "w"), ensure_ascii=False, indent=2)
    print("JSON ->", os.path.join(args.outdir, "summary.json"))


if __name__ == "__main__":
    main()
