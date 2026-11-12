"""第 2 任务（side×shape / hue×side）的 **AE 基线**评估：任意 AE latent 生成 → AE decode → SceneJudge。

与 scripts/eval_task2.py 同口径（G1/G2 both + counter 分解 + snap），只是把生成器换成在 AE latent
上训练的 MMDiT（gen.pt 内含 ae 路径与 ae_kind），解码用 AE decode。
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, r"D:\Pi")
from pi.data.multiobject import SceneJudge, render_text_mo  # noqa: E402
from scripts.eval_ae_generic import load_gen, gen_all  # noqa: E402
from scripts.eval_task2 import compute_g2_decomposition  # noqa: E402
from scripts.eval_multiobject import paired_bootstrap  # noqa: E402


def _load(prep, name):
    return np.load(os.path.join(prep, name))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="+", required=True, help="生成器目录列表（含 gen.pt）")
    ap.add_argument("--prep", type=str, default=r"D:\Pi\data\prepared")
    ap.add_argument("--prefix", type=str, default="ss2")
    ap.add_argument("--schema", choices=["side_shape", "hue_side"], default="side_shape")
    ap.add_argument("--outdir", type=str, required=True)
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--cfg", type=float, default=3.0)
    ap.add_argument("--seeds_g1", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--seeds_g2", nargs="+", type=int, default=[0, 1, 2, 3, 4, 5, 6, 7, 8, 9])
    args = ap.parse_args()

    from pi.utils.common import device, set_seed
    set_seed(0)
    dev = device()
    os.makedirs(args.outdir, exist_ok=True)
    p = args.prefix
    seen_imgs = _load(args.prep, f"{p}_test_seen_imgs.npy")
    seen_lab = _load(args.prep, f"{p}_test_seen_labels.npy")
    ho_imgs = _load(args.prep, f"{p}_test_heldout_imgs.npy")
    ho_lab = _load(args.prep, f"{p}_test_heldout_labels.npy")
    which = _load(args.prep, f"{p}_test_heldout_which.npy")
    judge = SceneJudge(64)
    cal = judge.score(np.concatenate([seen_imgs, ho_imgs]), np.concatenate([seen_lab, ho_lab]))
    print(f"[judge 校准] both={cal['both_acc']:.4f}")

    summary = {"meta": {"schema": args.schema, "prefix": p, "steps": args.steps, "cfg_scale": args.cfg,
                        "seeds_g1": args.seeds_g1, "seeds_g2": args.seeds_g2,
                        "judge_calibration_both": float(cal["both_acc"])}, "runs": []}
    for arm in args.arms:
        gen_path = os.path.join(arm, "gen.pt")
        if not os.path.exists(gen_path):
            print("SKIP missing", gen_path); continue
        name = os.path.basename(arm.rstrip("\\/"))
        print(f"\n===== {name} =====")
        ae, model, vocab, mu_s, sd_s, dcfg = load_gen(gen_path, dev)
        g1 = gen_all(ae, model, vocab, mu_s, sd_s, dev, seen_lab, args.seeds_g1, args.steps, args.cfg)
        g2 = gen_all(ae, model, vocab, mu_s, sd_s, dev, ho_lab, args.seeds_g2, args.steps, args.cfg)
        b1 = np.stack([judge.score(g1[s], seen_lab)["both_ok"] for s in range(g1.shape[0])])
        sc2 = [judge.score(g2[s], ho_lab) for s in range(g2.shape[0])]
        b2 = np.stack([s["both_ok"] for s in sc2])
        g1_acc = float(b1.mean()); g2_acc = float(b2.mean())
        ps2 = [{"seed": int(args.seeds_g2[s]), "preds": sc2[s]["preds"]} for s in range(len(sc2))]
        decomp = compute_g2_decomposition(ps2, ho_lab, which, args.schema)
        row = {"arm": name, "gen": gen_path, "G1_both": g1_acc, "G2_both": g2_acc,
               "G2_decomp": decomp, "G1_hits": b1.astype(int).tolist(),
               "G2_hits": b2.astype(int).tolist(), "per_seed_g2": [float(x) for x in b2.mean(1)],
               "gates": {"G1_seen_gt_09": bool(g1_acc > 0.90), "G2_heldout_in_10_50": bool(0.10 <= g2_acc <= 0.50)}}
        cd = decomp["counter_object"]
        snapk = "snap_to_canonical_shape_rate" if args.schema == "side_shape" else "snap_to_canonical_hue_rate"
        print(f"  G1={g1_acc:.3f} G2={g2_acc:.3f} (counter hue={cd['hue_acc']:.3f} "
              f"shape={cd['shape_acc']:.3f} snap={cd.get(snapk, float('nan')):.2f}) "
              f"G1gate={row['gates']['G1_seen_gt_09']} G2gate={row['gates']['G2_heldout_in_10_50']}")
        with open(os.path.join(args.outdir, f"{name}_eval.json"), "w", encoding="utf-8") as f:
            json.dump(row, f, ensure_ascii=False, indent=2)
        summary["runs"].append(row)
        del ae, model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    if summary["runs"]:
        summary["aggregate"] = {
            "G1_mean": float(np.mean([r["G1_both"] for r in summary["runs"]])),
            "G2_mean": float(np.mean([r["G2_both"] for r in summary["runs"]])),
            "G2_range": [float(min(r["G2_both"] for r in summary["runs"])),
                         float(max(r["G2_both"] for r in summary["runs"]))]}
    with open(os.path.join(args.outdir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("\nJSON ->", os.path.join(args.outdir, "summary.json"))


if __name__ == "__main__":
    main()
