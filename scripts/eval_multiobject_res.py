"""受控合成图像基准：mo2 G1/G2 评估（π-T 或 patch/VAE 表征，128²/256²）。

与 scripts/eval_multiobject_v2.py 的判级/统计口径一致，只是：
  · 支持 --res（64/128/256）与 --prefix（mo2_128 / mo2_256）；
  · 支持 --ae（patch/tvae 的 AE ckpt + train_gen_ae.py 的 gen.pt）；不传 --ae 时用 π tokenizer；
  · 解码按 batch 分块，避免 256² 一次解码 40 张图 OOM。

用法示例：
  python scripts/eval_multiobject_res.py --res 128 --prefix mo2_128 \
      --tokenizer runs/controlled_bench/tokenizers/128/pi_t/tokenizer.pt \
      --ckpt runs/controlled_bench/gens/128/pi_t_s0/gen.pt --outdir ...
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
from pi.data.multiobject_v2 import canonical_pairs  # noqa: E402
from pi.models.ae_registry import load_ae  # noqa: E402
from pi.models.dit import DiTConfig, MMDiTMicro  # noqa: E402
from pi.models.dit_improved import MMDiTMicroRouting  # noqa: E402
from pi.models.text_encoder import TextEncoder  # noqa: E402
from pi.data.shapes3d import SimpleVocab  # noqa: E402
from scripts.eval_multiobject import paired_bootstrap  # noqa: E402
from scripts.sample import load_models, sample, decode  # noqa: E402


def _load(prep, name):
    return np.load(os.path.join(prep, name))


def load_ae_models(gen_path, ae_path, dev):
    ck = torch.load(gen_path, map_location="cpu", weights_only=False)
    dcfg_dict = dict(ck["dcfg"])
    route_mask = bool(dcfg_dict.pop("route_mask", False))
    route_kind = dcfg_dict.pop("route_kind", ck.get("route_kind", None))
    route_filter = dcfg_dict.pop("route_filter", ck.get("route_filter", "all"))
    dcfg = DiTConfig(**dcfg_dict)
    # 运行时元信息：sample() 依据 model.cfg.route_mask / route_kind 决定路由方式。
    dcfg.route_mask = route_mask
    dcfg.route_kind = route_kind
    dcfg.route_filter = route_filter
    dcfg.slot_mu_x = ck.get("slot_mu_x", None)
    vocab = SimpleVocab([w for w in ck["vocab"] if not w.startswith("<")])
    vocab.itos = ck["vocab"]
    vocab.stoi = {w: i for i, w in enumerate(vocab.itos)}
    tenc = TextEncoder(len(vocab), max_len=dcfg.text_len, width=dcfg.text_width,
                       depth=dcfg.text_depth, heads=dcfg.heads)
    model_cls = MMDiTMicroRouting if route_mask else MMDiTMicro
    model = model_cls(dcfg, tenc).to(dev)
    model.load_state_dict(ck["model"])
    model.eval()
    ae, kind, acfg, mu_s, sd_s = load_ae(ae_path, dev)
    return ae, model, vocab, mu_s.to(dev), sd_s.to(dev), dcfg, kind


@torch.no_grad()
def gen_all(model, vocab, mu_s, sd_s, dev, labels, seeds, steps, cfg, decode_fn, chunk=8):
    texts = [render_text_mo(lab, 0.0, None) for lab in labels]
    out = []
    for s in seeds:
        z = sample(model, vocab, texts, mu_s, sd_s, dev, steps=steps, cfg_scale=cfg, seed=int(s))
        chunks = []
        for b0 in range(0, len(z), chunk):
            imgs = decode_fn(z[b0:b0 + chunk]).permute(0, 2, 3, 1).float().cpu().numpy()
            chunks.append(imgs)
        out.append(np.concatenate(chunks, axis=0))
    return np.stack(out, axis=0)      # (S, n, res, res, 3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tokenizer", default=None, help="π-T tokenizer（不传 --ae 时必需）")
    ap.add_argument("--ae", default=None, help="patch/tvae AE ckpt（传了就不需要 --tokenizer）")
    ap.add_argument("--prep", default=r"D:\Pi\data\prepared")
    ap.add_argument("--prefix", default="mo2_128")
    ap.add_argument("--res", type=int, default=128)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--cfg", type=float, default=3.0)
    ap.add_argument("--bootstrap", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    from pi.utils.common import device, set_seed
    set_seed(args.seed)
    dev = device()
    os.makedirs(args.outdir, exist_ok=True)
    print(f"device = {dev}  res={args.res}  prefix={args.prefix}")

    if args.ae:
        ae, model, vocab, mu_s, sd_s, dcfg, kind = load_ae_models(args.ckpt, args.ae, dev)
        tok = None
        def decode_fn(z):
            return ae.decode(z)
        print(f"[ae] kind={kind}  params={sum(p.numel() for p in ae.parameters())/1e6:.2f}M")
    else:
        if not args.tokenizer:
            raise SystemExit("--tokenizer is required unless --ae is given")
        tok, model, vocab, mu_s, sd_s, dcfg = load_models(args.ckpt, args.tokenizer, dev)
        def decode_fn(z):
            return decode(tok, z, args.res)
        print(f"[pi] image_size={tok.cfg.image_size}  params={sum(p.numel() for p in model.parameters())/1e6:.2f}M")

    p = args.prefix
    seen_imgs = _load(args.prep, f"{p}_test_seen_imgs.npy")
    seen_lab = _load(args.prep, f"{p}_test_seen_labels.npy")
    ho_imgs = _load(args.prep, f"{p}_test_heldout_imgs.npy")
    ho_lab = _load(args.prep, f"{p}_test_heldout_labels.npy")
    which = _load(args.prep, f"{p}_test_heldout_which.npy")
    print(f"G1 {len(seen_lab)} scenes  G2 {len(ho_lab)} scenes  seeds={args.seeds}")

    judge = SceneJudge(res=args.res)
    cal = judge.score(np.concatenate([seen_imgs, ho_imgs]), np.concatenate([seen_lab, ho_lab]))
    print(f"[judge] both={cal['both_acc']:.4f} left={cal['left_acc']:.4f} right={cal['right_acc']:.4f}")
    calibrated_ok = bool(cal["both_acc"] >= 0.99)

    g1 = gen_all(model, vocab, mu_s, sd_s, dev, seen_lab, args.seeds, args.steps, args.cfg, decode_fn)
    g2 = gen_all(model, vocab, mu_s, sd_s, dev, ho_lab, args.seeds, args.steps, args.cfg, decode_fn)

    def eval_basic(imgs_by_seed, labels):
        S, n = imgs_by_seed.shape[:2]
        both = np.zeros((S, n), bool)
        left = np.zeros((S, n), bool)
        right = np.zeros((S, n), bool)
        per_seed = []
        for s in range(S):
            sc = judge.score(imgs_by_seed[s], labels)
            both[s] = sc["both_ok"]
            left[s] = sc["left_ok"]
            right[s] = sc["right_ok"]
            sc["seed"] = int(args.seeds[s])
            per_seed.append(sc)
        return both, left, right, per_seed

    b1, l1, r1, ps1 = eval_basic(g1, seen_lab)
    b2, l2, r2, ps2 = eval_basic(g2, ho_lab)
    g1_acc = float(b1.mean()); g2_acc = float(b2.mean())
    obs, lo, hi = paired_bootstrap(b1.reshape(-1), b2.reshape(-1), B=args.bootstrap, seed=args.seed)

    can_shapes = {}
    for h, s in canonical_pairs(2):
        can_shapes.setdefault(h, set()).add(s)
    cnt_hue_ok = cnt_shape_ok = cnt_both = 0
    partner_hue_ok = partner_shape_ok = partner_both = 0
    cat = {"both_ok": 0, "hue_ok_shape_bad": 0, "shape_ok_hue_bad": 0, "both_bad": 0}
    snap = 0
    n_cnt = n_partner = 0
    for sc in ps2:
        pr = sc["preds"]
        for i in range(len(ho_lab)):
            lab = ho_lab[i]; w = int(which[i])
            if w == 0:
                th, ts = int(lab[0]), int(lab[1]); ph, ps = pr["left_hue"][i], pr["left_shape"][i]
                oth, ots = int(lab[2]), int(lab[3]); poh, pos = pr["right_hue"][i], pr["right_shape"][i]
            else:
                th, ts = int(lab[2]), int(lab[3]); ph, ps = pr["right_hue"][i], pr["right_shape"][i]
                oth, ots = int(lab[0]), int(lab[1]); poh, pos = pr["left_hue"][i], pr["left_shape"][i]
            hue_ok = bool(ph == th); shape_ok = bool(ps == ts)
            cnt_hue_ok += int(hue_ok); cnt_shape_ok += int(shape_ok); cnt_both += int(hue_ok and shape_ok)
            if hue_ok and shape_ok:
                cat["both_ok"] += 1
            elif hue_ok and not shape_ok:
                cat["hue_ok_shape_bad"] += 1
                if int(ps) in can_shapes.get(th, set()):
                    snap += 1
            elif (not hue_ok) and shape_ok:
                cat["shape_ok_hue_bad"] += 1
            else:
                cat["both_bad"] += 1
            n_cnt += 1
            phue_ok = bool(poh == oth); pshape_ok = bool(pos == ots)
            partner_hue_ok += int(phue_ok); partner_shape_ok += int(pshape_ok)
            partner_both += int(phue_ok and pshape_ok); n_partner += 1

    def frac(a, b): return float(a / b) if b else float("nan")
    g2_decomp = {
        "counter_object": {
            "n": n_cnt, "hue_acc": frac(cnt_hue_ok, n_cnt), "shape_acc": frac(cnt_shape_ok, n_cnt),
            "paired_acc": frac(cnt_both, n_cnt), "cat_both_ok": frac(cat["both_ok"], n_cnt),
            "cat_hue_ok_shape_bad": frac(cat["hue_ok_shape_bad"], n_cnt),
            "cat_shape_ok_hue_bad": frac(cat["shape_ok_hue_bad"], n_cnt),
            "cat_both_bad": frac(cat["both_bad"], n_cnt),
            "snap_to_canonical_shape_rate": frac(snap, cat["hue_ok_shape_bad"]) if cat["hue_ok_shape_bad"] else 0.0,
        },
        "partner_object": {
            "n": n_partner, "hue_acc": frac(partner_hue_ok, n_partner),
            "shape_acc": frac(partner_shape_ok, n_partner), "paired_acc": frac(partner_both, n_partner),
        },
    }

    g1_ok = g1_acc > 0.90
    g2_ok = (0.10 <= g2_acc <= 0.50)
    print("\n" + "=" * 72)
    print(f"  G1 both={g1_acc:.3f} left={float(l1.mean()):.3f} right={float(r1.mean()):.3f} => {'PASS' if g1_ok else 'FAIL'}")
    print(f"  G2 both={g2_acc:.3f} left={float(l2.mean()):.3f} right={float(r2.mean()):.3f} => {'PASS(in 10-50%)' if g2_ok else 'FAIL'}")
    cd = g2_decomp["counter_object"]
    print(f"  counter: hue={cd['hue_acc']:.3f} shape={cd['shape_acc']:.3f} paired={cd['paired_acc']:.3f} snap={cd['snap_to_canonical_shape_rate']:.3f}")
    print(f"  G1-G2={obs:.4f} 95%CI[{lo:.4f},{hi:.4f}]")
    print("=" * 72)

    payload = {
        "meta": {"ckpt": args.ckpt, "tokenizer": args.tokenizer, "ae": args.ae,
                 "prep": args.prep, "prefix": p, "res": args.res, "steps": args.steps,
                 "cfg_scale": args.cfg, "seeds": args.seeds},
        "calibration": {"both_acc": cal["both_acc"], "left_acc": cal["left_acc"],
                        "right_acc": cal["right_acc"], "calibrated_ok": calibrated_ok},
        "gates": {"G1_seen_gt_09": {"acc": g1_acc, "pass": bool(g1_ok), "threshold": 0.90},
                   "G2_heldout_in_10_50": {"acc": g2_acc, "pass": bool(g2_ok), "range": [0.10, 0.50]}},
        "summary": {"G1_both": g1_acc, "G1_left": float(l1.mean()), "G1_right": float(r1.mean()),
                    "G2_both": g2_acc, "G2_left": float(l2.mean()), "G2_right": float(r2.mean()),
                    "diff_G1_minus_G2": obs, "ci95": [lo, hi], "bootstrap_B": args.bootstrap},
        "g2_decomposition": g2_decomp,
        "per_seed": {"seen": [{"seed": int(ps1[s]["seed"]), "both_acc": ps1[s]["both_acc"]} for s in range(len(ps1))],
                     "heldout": [{"seed": int(ps2[s]["seed"]), "both_acc": ps2[s]["both_acc"]} for s in range(len(ps2))]},
    }
    jpath = os.path.join(args.outdir, "eval.json")
    with open(jpath, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print("JSON ->", jpath)


if __name__ == "__main__":
    main()
