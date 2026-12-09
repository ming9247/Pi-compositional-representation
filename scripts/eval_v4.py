"""docs/29 C1/C2 生成器评估（π / patch-AE 统一口径）：G1/G2 双门槛 + counter 物体分解。

口径与 mo2 一致：
· all = **所有物体 (hue,shape) 同时正确**（C1 即单物体；C2 即三物体全对）= G1/G2 主指标。
· G1 = test_seen（全 canonical）；G2 = test_heldout（恰好一个物体 counter）。
· 附 counter 物体分解：hue_acc / shape_acc / paired_acc / 四分类 / snap-to-canonical。
· 判级 NObjectJudge（同渲染器候选参考，真值校准≈1.0）。
· 采样 cfg3 / steps60；G1 5 生成种子、G2 10 生成种子（与 mo2 对齐）。

用法::
    & $py scripts\\eval_v4.py --task c2 --prefix c2 --outdir runs/task2v4/eval_c2 \
        --arms runs/gen_c2_pi_s0 runs/gen_c2_b2_s0 ...
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, r"D:\Pi")
from pi.data.multiobject import build_mo_vocab  # noqa: E402
from pi.data.multiobject_v4 import (  # noqa: E402
    NObjectJudge, canonical_pairs, render_text_task,
)
from pi.models.dit import DiTConfig, MMDiTMicro  # noqa: E402
from pi.models.func_tokenizer import FuncConfig, FuncTokenizer  # noqa: E402
from pi.models.patch_ae import PatchAE, PatchAEConfig  # noqa: E402
from pi.models.text_encoder import TextEncoder  # noqa: E402
from pi.utils.common import device, set_seed  # noqa: E402


def grid_coords(n, dev):
    ys, xs = torch.meshgrid(torch.linspace(-1, 1, n, device=dev),
                            torch.linspace(-1, 1, n, device=dev), indexing="ij")
    return torch.stack([xs, ys], dim=-1).reshape(-1, 2)


def load_gen(gen_path, dev):
    ck = torch.load(gen_path, map_location="cpu", weights_only=False)
    repr_ = ck.get("repr", "patch_ae")
    vocab = build_mo_vocab()
    vocab.itos = ck["vocab"]; vocab.stoi = {w: i for i, w in enumerate(vocab.itos)}
    dcfg_dict = dict(ck["dcfg"])
    for _k in ("route_mask", "route_kind", "route_filter"):
        dcfg_dict.pop(_k, None)
    dcfg = DiTConfig(**dcfg_dict)
    tenc = TextEncoder(len(vocab), max_len=dcfg.text_len, width=dcfg.text_width,
                       depth=dcfg.text_depth, heads=dcfg.heads)
    model = MMDiTMicro(dcfg, tenc).to(dev); model.load_state_dict(ck["model"]); model.eval()
    mu_s, sd_s = ck["stats"]
    mu_s = mu_s.to(dev) if isinstance(mu_s, torch.Tensor) else torch.tensor(mu_s, device=dev)
    sd_s = sd_s.to(dev) if isinstance(sd_s, torch.Tensor) else torch.tensor(sd_s, device=dev)
    if repr_.startswith("a2cb") or repr_ == "pi_factorized_cb":
        from pi.models.ae_registry import load_ae
        ae, _k, _c, mu_s, sd_s = load_ae(ck["ae"], dev)
        mu_s = mu_s.to(dev) if isinstance(mu_s, torch.Tensor) else torch.tensor(mu_s, device=dev)
        sd_s = sd_s.to(dev) if isinstance(sd_s, torch.Tensor) else torch.tensor(sd_s, device=dev)
        return {"kind": "a2cb", "ae": ae, "model": model, "vocab": vocab,
                "mu_s": mu_s, "sd_s": sd_s, "dcfg": dcfg}
    if repr_.startswith("pi"):
        tok_path = ck["args"]["tokenizer"]
        fcfg = FuncConfig(**ck["fcfg"])
        tok = FuncTokenizer(fcfg).to(dev)
        tck = torch.load(tok_path, map_location="cpu", weights_only=False)
        tok.load_state_dict(tck["model"]); tok.eval()
        for p in tok.parameters():
            p.requires_grad_(False)
        return {"kind": "pi", "tok": tok, "feat_dim": fcfg.feat_dim,
                "model": model, "vocab": vocab, "mu_s": mu_s, "sd_s": sd_s, "dcfg": dcfg}
    else:
        ack = torch.load(ck["ae"], map_location="cpu", weights_only=False)
        acfg = PatchAEConfig(**ack["cfg"])
        ae = PatchAE(acfg).to(dev); ae.load_state_dict(ack["model"]); ae.eval()
        for p in ae.parameters():
            p.requires_grad_(False)
        return {"kind": "patch", "ae": ae, "model": model, "vocab": vocab,
                "mu_s": mu_s, "sd_s": sd_s, "dcfg": dcfg}


@torch.no_grad()
def sample_z(model, vocab, texts, mu_s, sd_s, dev, steps=60, cfg_scale=3.0,
             uncond_text="a shape", seed=0):
    g = torch.Generator(device=dev).manual_seed(seed)
    n = len(texts)
    K = model.cfg.n_slots; d = model.cfg.prim_dim
    z = torch.randn(n, K, d, device=dev, generator=g)

    def embed(ts):
        ids, msks = [], []
        for t in ts:
            i, m = vocab.encode(t, max_len=model.cfg.text_len)
            ids.append(i); msks.append(m)
        return (torch.tensor(np.asarray(ids, np.int64), device=dev),
                torch.tensor(np.asarray(msks, bool), device=dev))

    c_ids, c_msk = embed(texts); u_ids, u_msk = embed([uncond_text] * n)
    c_emb = model.text_encoder(c_ids, c_msk); u_emb = model.text_encoder(u_ids, u_msk)
    dt = 1.0 / steps
    for i in range(steps):
        t = torch.full((n,), i * dt, device=dev)
        v_c = model(z, t, text_emb=c_emb); v_u = model(z, t, text_emb=u_emb)
        z = z + dt * (v_u + cfg_scale * (v_c - v_u))
    return z * sd_s + mu_s


def decode(gen, z, res=64):
    if gen["kind"] == "pi":
        tok = gen["tok"]; fd = gen["feat_dim"]
        mu = z[..., 0:2]; sigma = z[..., 2:4].clamp(1e-3, 1.0); h = z[..., 4:4 + fd]
        g = grid_coords(res, z.device)[None].expand(z.shape[0], -1, -1)
        rgb, _ = tok.decode((mu, sigma, h), g, None)
        return rgb.clamp(0, 1).reshape(-1, res, res, 3).float().cpu().numpy()
    else:
        return gen["ae"].decode(z).clamp(0, 1).permute(0, 2, 3, 1).float().cpu().numpy()


def gen_all(gen, task, labels, seeds, steps, cfg):
    texts = [render_text_task(task, lab, 0.0, None) for lab in labels]
    dev = next(gen["model"].parameters()).device
    out = []
    with torch.no_grad():
        for s in seeds:
            z = sample_z(gen["model"], gen["vocab"], texts, gen["mu_s"], gen["sd_s"],
                         dev, steps=steps, cfg_scale=cfg, seed=int(s))
            out.append(decode(gen, z))
    return np.stack(out, 0)


def counter_decomp(sc_list, ho_lab, which, task, shapes_per_hue=2):
    n_obj = (ho_lab.shape[1] // 2)
    can_shapes = {}
    for h, s in canonical_pairs(shapes_per_hue):
        can_shapes.setdefault(h, set()).add(s)
    hue_ok = shape_ok = both = snap = n = 0
    partner_ok = partner_n = 0
    cat = {"both_ok": 0, "hue_ok_shape_bad": 0, "shape_ok_hue_bad": 0, "both_bad": 0}
    for sc in sc_list:
        pr = sc["preds"]
        for i in range(len(ho_lab)):
            lab = ho_lab[i]; j = int(which[i])
            th, ts = int(lab[2 * j]), int(lab[2 * j + 1])
            ph = int(pr[f"o{j}_hue"][i]); ps = int(pr[f"o{j}_shape"][i])
            ho = ph == th; so = ps == ts
            hue_ok += int(ho); shape_ok += int(so); both += int(ho and so); n += 1
            if ho and so: cat["both_ok"] += 1
            elif ho and not so:
                cat["hue_ok_shape_bad"] += 1
                if ps in can_shapes.get(th, set()): snap += 1
            elif (not ho) and so: cat["shape_ok_hue_bad"] += 1
            else: cat["both_bad"] += 1
            ok_all = True
            for jj in range(n_obj):
                if jj == j: continue
                if not (int(pr[f"o{jj}_hue"][i]) == int(lab[2 * jj]) and
                        int(pr[f"o{jj}_shape"][i]) == int(lab[2 * jj + 1])):
                    ok_all = False; break
            partner_ok += int(ok_all); partner_n += 1

    def frac(a, b): return float(a / b) if b else float("nan")
    return {
        "counter_object": {
            "n": n, "hue_acc": frac(hue_ok, n), "shape_acc": frac(shape_ok, n),
            "paired_acc": frac(both, n), "cat_both_ok": frac(cat["both_ok"], n),
            "cat_hue_ok_shape_bad": frac(cat["hue_ok_shape_bad"], n),
            "cat_shape_ok_hue_bad": frac(cat["shape_ok_hue_bad"], n),
            "cat_both_bad": frac(cat["both_bad"], n),
            "snap_to_canonical_shape_rate": frac(snap, cat["hue_ok_shape_bad"])
                                            if cat["hue_ok_shape_bad"] else 0.0,
        },
        "partner_objects_all_ok_rate": frac(partner_ok, partner_n),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["c1", "c2"], required=True)
    ap.add_argument("--prefix", type=str, required=True)
    ap.add_argument("--arms", nargs="+", required=True, help="生成器目录列表")
    ap.add_argument("--prep", type=str, default=r"D:\Pi\data\prepared")
    ap.add_argument("--outdir", type=str, required=True)
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--cfg", type=float, default=3.0)
    ap.add_argument("--seeds_g1", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--seeds_g2", nargs="+", type=int, default=[0, 1, 2, 3, 4, 5, 6, 7, 8, 9])
    ap.add_argument("--bootstrap", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    set_seed(args.seed)
    dev = device()
    os.makedirs(args.outdir, exist_ok=True)
    p = args.prefix
    seen_lab = np.load(os.path.join(args.prep, f"{p}_test_seen_labels.npy"))
    seen_imgs = np.load(os.path.join(args.prep, f"{p}_test_seen_imgs.npy"))
    ho_lab = np.load(os.path.join(args.prep, f"{p}_test_heldout_labels.npy"))
    ho_imgs = np.load(os.path.join(args.prep, f"{p}_test_heldout_imgs.npy"))
    which = np.load(os.path.join(args.prep, f"{p}_test_heldout_which.npy"))
    print(f"task={args.task} prefix={p} G1={len(seen_lab)} G2={len(ho_lab)} "
          f"seeds_g1={args.seeds_g1} seeds_g2={args.seeds_g2}")

    judge = NObjectJudge(args.task, res=64)
    cal = judge.score(np.concatenate([seen_imgs, ho_imgs], 0),
                      np.concatenate([seen_lab, ho_lab], 0))
    print(f"[judge 校准] all_acc={cal['all_acc']:.4f} obj_acc={cal['obj_acc']}")

    summary = {"meta": {"task": args.task, "prefix": p, "steps": args.steps,
                        "cfg_scale": args.cfg, "seeds_g1": args.seeds_g1,
                        "seeds_g2": args.seeds_g2, "judge_calib_all": float(cal["all_acc"])},
               "runs": []}
    for arm in args.arms:
        gp = os.path.join(arm, "gen.pt")
        if not os.path.exists(gp):
            print("SKIP missing", gp); continue
        name = os.path.basename(arm.rstrip("\\/"))
        print(f"\n===== {name} =====")
        gen = load_gen(gp, dev)
        g1 = gen_all(gen, args.task, seen_lab, args.seeds_g1, args.steps, args.cfg)
        g2 = gen_all(gen, args.task, ho_lab, args.seeds_g2, args.steps, args.cfg)
        sc1 = [judge.score(g1[s], seen_lab) for s in range(g1.shape[0])]
        sc2 = [judge.score(g2[s], ho_lab) for s in range(g2.shape[0])]
        b1 = np.stack([s["all_ok"] for s in sc1]); b2 = np.stack([s["all_ok"] for s in sc2])
        g1_acc = float(b1.mean()); g2_acc = float(b2.mean())
        decomp = counter_decomp(sc2, ho_lab, which, args.task)
        row = {"arm": name, "gen": gp, "kind": gen["kind"],
               "G1_all": g1_acc, "G2_all": g2_acc,
               "G1_obj_acc": [float(np.mean([s["obj_acc"][j] for s in sc1]))
                              for j in range(seen_lab.shape[1] // 2)],
               "G2_obj_acc": [float(np.mean([s["obj_acc"][j] for s in sc2]))
                              for j in range(ho_lab.shape[1] // 2)],
               "G2_decomp": decomp,
               "G1_hits": b1.astype(int).tolist(), "G2_hits": b2.astype(int).tolist(),
               "per_seed_g1": [float(x) for x in b1.mean(1)],
               "per_seed_g2": [float(x) for x in b2.mean(1)]}
        print(f"  G1={g1_acc:.3f} G2={g2_acc:.3f}  counter(hue={decomp['counter_object']['hue_acc']:.3f} "
              f"shape={decomp['counter_object']['shape_acc']:.3f} "
              f"paired={decomp['counter_object']['paired_acc']:.3f} "
              f"snap={decomp['counter_object']['snap_to_canonical_shape_rate']:.2f})")
        with open(os.path.join(args.outdir, f"{name}_eval.json"), "w", encoding="utf-8") as f:
            json.dump(row, f, ensure_ascii=False, indent=2)
        summary["runs"].append(row)
        del gen
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if summary["runs"]:
        summary["aggregate"] = {
            "G1_mean": float(np.mean([r["G1_all"] for r in summary["runs"]])),
            "G2_mean": float(np.mean([r["G2_all"] for r in summary["runs"]])),
            "G2_range": [float(min(r["G2_all"] for r in summary["runs"])),
                         float(max(r["G2_all"] for r in summary["runs"]))]}
    with open(os.path.join(args.outdir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("\nJSON ->", os.path.join(args.outdir, "summary.json"))


if __name__ == "__main__":
    main()
