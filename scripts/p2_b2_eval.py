"""B2（T-Patch）评估：在 AE latent 上采样 → AE decode → SceneJudge，算 G1/G2 + counter 分解。

与 eval_multiobject_v2 完全同口径（cfg3、steps60；G1 5 种子、G2 10 种子；both=两物体同时正确），
只把 decode 从 FuncTokenizer 换成 T-Patch AE。
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, r"D:\Pi")
from pi.data.multiobject import SceneJudge  # noqa: E402
from pi.data.multiobject_v2 import canonical_pairs  # noqa: E402
from pi.models.dit import DiTConfig, MMDiTMicro  # noqa: E402
from pi.models.patch_ae import PatchAE, PatchAEConfig  # noqa: E402
from pi.models.text_encoder import TextEncoder  # noqa: E402
from pi.data.shapes3d import SimpleVocab  # noqa: E402
from pi.utils.common import device, set_seed  # noqa: E402


def load_b2(gen_path, ae_path, dev):
    ck = torch.load(gen_path, map_location="cpu", weights_only=False)
    ack = torch.load(ae_path, map_location="cpu", weights_only=False)
    acfg = PatchAEConfig(**ack["cfg"])
    ae = PatchAE(acfg).to(dev); ae.load_state_dict(ack["model"]); ae.eval()
    vocab = SimpleVocab([w for w in ck["vocab"] if not w.startswith("<")])
    vocab.itos = ck["vocab"]; vocab.stoi = {w: i for i, w in enumerate(vocab.itos)}
    dcfg = DiTConfig(**ck["dcfg"])
    tenc = TextEncoder(len(vocab), max_len=dcfg.text_len, width=dcfg.text_width,
                       depth=dcfg.text_depth, heads=dcfg.heads)
    model = MMDiTMicro(dcfg, tenc).to(dev); model.load_state_dict(ck["model"]); model.eval()
    mu_s, sd_s = ck["stats"]
    return ae, model, vocab, mu_s.to(dev), sd_s.to(dev), dcfg


@torch.no_grad()
def sample_tpatch(model, vocab, cond_texts, mu_s, sd_s, dev, steps=60, cfg_scale=3.0,
                  uncond_text="a shape", seed=0):
    g = torch.Generator(device=dev).manual_seed(seed)
    n = len(cond_texts)
    K = model.cfg.n_slots; d = model.cfg.prim_dim
    z = torch.randn(n, K, d, device=dev, generator=g)

    def embed(texts):
        ids, msks = [], []
        for t in texts:
            i, m = vocab.encode(t, max_len=model.cfg.text_len)
            ids.append(i); msks.append(m)
        return torch.tensor(np.asarray(ids, np.int64), device=dev), torch.tensor(np.asarray(msks, bool), device=dev)

    c_ids, c_msk = embed(cond_texts)
    u_ids, u_msk = embed([uncond_text] * n)
    c_emb = model.text_encoder(c_ids, c_msk)
    u_emb = model.text_encoder(u_ids, u_msk)
    dt = 1.0 / steps
    for i in range(steps):
        t = torch.full((n,), i * dt, device=dev)
        v_c = model(z, t, text_emb=c_emb)
        v_u = model(z, t, text_emb=u_emb)
        v = v_u + cfg_scale * (v_c - v_u)
        z = z + dt * v
    return z * sd_s + mu_s


def gen_all(ae, model, vocab, mu_s, sd_s, dev, labels, seeds, steps, cfg):
    from pi.data.multiobject import render_text_mo
    texts = [render_text_mo(lab, 0.0, None) for lab in labels]
    out = []
    with torch.no_grad():
        for s in seeds:
            z = sample_tpatch(model, vocab, texts, mu_s, sd_s, dev, steps=steps, cfg_scale=cfg, seed=int(s))
            imgs = ae.decode(z).clamp(0, 1).permute(0, 2, 3, 1).float().cpu().numpy()
            out.append(imgs)
    return np.stack(out, 0)


def counter_decomp(preds, labels, which, shapes_per_hue=2):
    can_shapes = {}
    for h, s in canonical_pairs(shapes_per_hue):
        can_shapes.setdefault(h, set()).add(s)
    hue_ok = shape_ok = both = snap = n = 0
    cat = {"both_ok": 0, "hue_ok_shape_bad": 0, "shape_ok_hue_bad": 0, "both_bad": 0}
    for i in range(len(labels)):
        lab = labels[i]; w = int(which[i])
        if w == 0:
            th, ts = int(lab[0]), int(lab[1]); ph, ps = preds["left_hue"][i], preds["left_shape"][i]
        else:
            th, ts = int(lab[2]), int(lab[3]); ph, ps = preds["right_hue"][i], preds["right_shape"][i]
        ho = bool(ph == th); so = bool(ps == ts)
        hue_ok += int(ho); shape_ok += int(so); both += int(ho and so)
        if ho and so: cat["both_ok"] += 1
        elif ho and not so:
            cat["hue_ok_shape_bad"] += 1
            if int(ps) in can_shapes.get(th, set()): snap += 1
        elif (not ho) and so: cat["shape_ok_hue_bad"] += 1
        else: cat["both_bad"] += 1
        n += 1

    def frac(a, b): return float(a / b) if b else float("nan")
    return {"n": n, "hue_acc": frac(hue_ok, n), "shape_acc": frac(shape_ok, n),
            "paired_acc": frac(both, n), "cat_both_ok": frac(cat["both_ok"], n),
            "cat_hue_ok_shape_bad": frac(cat["hue_ok_shape_bad"], n),
            "cat_shape_ok_hue_bad": frac(cat["shape_ok_hue_bad"], n),
            "cat_both_bad": frac(cat["both_bad"], n),
            "snap_to_canonical_shape_rate": frac(snap, cat["hue_ok_shape_bad"]) if cat["hue_ok_shape_bad"] else 0.0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="+", default=None,
                    help="生成器目录列表（默认 runs/gen_mo2_tpatch_s{0,1,2}）")
    ap.add_argument("--ae", type=str, default=r"D:\Pi\runs\tokenizer_patch_mo2\patch_ae.pt")
    ap.add_argument("--prep", type=str, default=r"D:\Pi\data\prepared")
    ap.add_argument("--prefix", type=str, default="mo2")
    ap.add_argument("--outdir", type=str, default=r"D:\Pi\runs\p2\b2_eval")
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--cfg", type=float, default=3.0)
    ap.add_argument("--seeds_g1", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--seeds_g2", nargs="+", type=int, default=[0, 1, 2, 3, 4, 5, 6, 7, 8, 9])
    args = ap.parse_args()

    set_seed(0)
    dev = device()
    os.makedirs(args.outdir, exist_ok=True)
    arms = args.arms or [rf"D:\Pi\runs\gen_mo2_tpatch_s{s}" for s in (0, 1, 2)]
    p = args.prefix
    seen_lab = np.load(os.path.join(args.prep, f"{p}_test_seen_labels.npy"))
    seen_imgs = np.load(os.path.join(args.prep, f"{p}_test_seen_imgs.npy"))
    ho_lab = np.load(os.path.join(args.prep, f"{p}_test_heldout_labels.npy"))
    ho_imgs = np.load(os.path.join(args.prep, f"{p}_test_heldout_imgs.npy"))
    which = np.load(os.path.join(args.prep, f"{p}_test_heldout_which.npy"))
    judge = SceneJudge(64)
    cal = judge.score(np.concatenate([seen_imgs, ho_imgs], 0), np.concatenate([seen_lab, ho_lab], 0))
    print(f"[judge 校准] both={cal['both_acc']:.4f}")

    summary = {"meta": {"ae": args.ae, "steps": args.steps, "cfg_scale": args.cfg,
                        "seeds_g1": args.seeds_g1, "seeds_g2": args.seeds_g2,
                        "judge_calibration_both": float(cal["both_acc"])}, "runs": []}
    for arm in arms:
        gen_path = os.path.join(arm, "gen.pt")
        if not os.path.exists(gen_path):
            print("SKIP (missing)", gen_path); continue
        name = os.path.basename(arm.rstrip("\\/"))
        print(f"\n===== {name} =====")
        ae, model, vocab, mu_s, sd_s, dcfg = load_b2(gen_path, args.ae, dev)
        g1 = gen_all(ae, model, vocab, mu_s, sd_s, dev, seen_lab, args.seeds_g1, args.steps, args.cfg)
        g2 = gen_all(ae, model, vocab, mu_s, sd_s, dev, ho_lab, args.seeds_g2, args.steps, args.cfg)
        b1 = np.stack([judge.score(g1[s], seen_lab)["both_ok"] for s in range(g1.shape[0])])
        sc2 = [judge.score(g2[s], ho_lab) for s in range(g2.shape[0])]
        b2 = np.stack([s["both_ok"] for s in sc2])
        g1_acc = float(b1.mean()); g2_acc = float(b2.mean())
        merge = {k: np.concatenate([sc2[s]["preds"][k] for s in range(len(sc2))], 0) for k in sc2[0]["preds"]}
        decomp = counter_decomp(merge, np.tile(ho_lab, (len(sc2), 1)), np.tile(which, len(sc2)))
        row = {"arm": name, "gen": gen_path, "G1_both": g1_acc, "G2_both": g2_acc,
               "G2_decomp": decomp,
               "G1_hits": b1.astype(int).tolist(), "G2_hits": b2.astype(int).tolist(),
               "per_seed_g2": [float(x) for x in b2.mean(1)]}
        print(f"  G1={g1_acc:.3f} G2={g2_acc:.3f} (counter hue={decomp['hue_acc']:.3f} "
              f"shape={decomp['shape_acc']:.3f} snap={decomp['snap_to_canonical_shape_rate']:.2f})")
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
                         float(max(r["G2_both"] for r in summary["runs"]))],
        }
    with open(os.path.join(args.outdir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("\nJSON ->", os.path.join(args.outdir, "summary.json"))


if __name__ == "__main__":
    main()
