"""③：采样期在线因子控制（subspace-CFG）——指向"形状参考 A + 颜色参考 B"两个 prompt，
由采样器**在因子子空间分别引导**直接合成目标组合。
  token=[μ,σ,h_s | h_c]；形状子空间 0:12 用 A 的速度、颜色子空间 12:20 用 B 的速度。
对照：(i) 普通整句提示（直接给目标组合文本）；(ii) 事后因子移植（docs/109）。
诚实前提：A2-CB 普通提示 G2 已≈1.0，故本实验主看"可控接口"而非提升 G2。
"""
import sys, json, argparse
import numpy as np
import torch
sys.path.insert(0, r"D:\Pi")
from pi.utils.common import device, set_seed
from pi.data.multiobject import SceneJudge, render_text_mo, render_scene_label
from pi.data.multiobject_v2 import counter_pairs
from scripts.eval_multiobject_res import load_ae_models
from scripts.sample import sample

PREP = r"D:\Pi\data\prepared"
GEN = r"D:\Pi\runs\pi_adapt\piG0_s0\gen.pt"
AE = r"D:\Pi\runs\factorization\tokenizers\a2cb\a2cb_ae.pt"
SHAPE_CH = slice(0, 12)   # μ,σ,h_s
COLOR_CH = slice(12, 20)  # h_c


@torch.no_grad()
def sample_subspace(model, vocab, t_shape, t_color, mu_s, sd_s, dev, steps, cfg, seed, wshape=1.0, wcolor=1.0):
    g = torch.Generator(device=dev).manual_seed(int(seed))
    n = len(t_shape); k = model.cfg.n_slots
    z = torch.randn(n, k, model.cfg.prim_dim, device=dev, generator=g)

    def emb(texts):
        ids, msks = [], []
        for t in texts:
            i, m = vocab.encode(t, max_len=model.cfg.text_len); ids.append(i); msks.append(m)
        return model.text_encoder(torch.tensor(ids, device=dev), torch.tensor(msks, device=dev))

    es = emb(t_shape); ec = emb(t_color); eu = emb(["a shape"] * n)
    dt = 1.0 / steps
    for i in range(steps):
        t = torch.full((n,), i * dt, device=dev)
        vu = model(z, t, text_emb=eu)
        vs = model(z, t, text_emb=es)
        vc = model(z, t, text_emb=ec)
        v = vu.clone()
        v[..., SHAPE_CH] = vu[..., SHAPE_CH] + wshape * (vs[..., SHAPE_CH] - vu[..., SHAPE_CH])
        v[..., COLOR_CH] = vu[..., COLOR_CH] + wcolor * (vc[..., COLOR_CH] - vu[..., COLOR_CH])
        z = z + dt * v
    return z * sd_s + mu_s


def acc_vs(preds, exp):
    lh = preds["left_hue"] == exp[:, 0]; ls = preds["left_shape"] == exp[:, 1]
    rh = preds["right_hue"] == exp[:, 2]; rs = preds["right_shape"] == exp[:, 3]
    L = lh & ls; R = rh & rs
    return dict(both=float((L & R).mean()), hue=float((lh.mean() + rh.mean()) / 2),
                shape=float((ls.mean() + rs.mean()) / 2), L=L, R=R)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", default=GEN); ap.add_argument("--ae", default=AE)
    ap.add_argument("--res", type=int, default=128)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--steps", type=int, default=60); ap.add_argument("--cfg", type=float, default=3.0)
    args = ap.parse_args()
    set_seed(0); dev = device()
    ae, model, vocab, mu_s, sd_s, dcfg, kind = load_ae_models(args.gen, args.ae, dev)
    assert not getattr(dcfg, "route_mask", False), "本实验假定无路由"
    judge = SceneJudge(res=args.res); cnt = set(counter_pairs(2))

    lab = np.load(f"{PREP}\\mo2_{args.res}_test_seen_labels.npy")
    rng = np.random.default_rng(0); perm = rng.permutation(len(lab))
    A = lab; B = lab[perm]
    exp = np.stack([B[:, 0], A[:, 1], B[:, 2], A[:, 3], A[:, 4], A[:, 5]], 1)   # (B色, A形)
    tA = [render_text_mo(l, 0.0, None) for l in A]   # 形状参考
    tB = [render_text_mo(l, 0.0, None) for l in B]   # 颜色参考
    tT = [render_text_mo(l, 0.0, None) for l in exp] # 目标组合整句（plain 对照）

    agg = {"plain_full": [], "subspace": []}
    cnt_ok = cnt_n = 0
    for s in args.seeds:
        # (i) 普通整句提示：直接给目标组合文本
        zp = sample(model, vocab, tT, mu_s, sd_s, dev, steps=args.steps, cfg_scale=args.cfg, seed=int(s))
        agg["plain_full"].append(acc_vs(judge.score(ae.decode(zp).clamp(0,1).permute(0,2,3,1).cpu().numpy(), exp)["preds"], exp))
        # (ii) subspace-CFG：形状子空间听 A、颜色子空间听 B
        zs = sample_subspace(model, vocab, tA, tB, mu_s, sd_s, dev, args.steps, args.cfg, seed=s)
        a = acc_vs(judge.score(ae.decode(zs).clamp(0,1).permute(0,2,3,1).cpu().numpy(), exp)["preds"], exp)
        agg["subspace"].append(a)
        for i in range(len(exp)):
            for side in ("left", "right"):
                base = 0 if side == "left" else 2
                if (int(exp[i][base]), int(exp[i][base+1])) in cnt:
                    cnt_n += 1; cnt_ok += int((a["L"] if side == "left" else a["R"])[i])
        if s == args.seeds[0]:
            try:
                import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
                m = min(4, len(exp))
                gt = np.stack([render_scene_label(l, res=args.res) for l in exp[:m]])
                imP = ae.decode(zp).clamp(0,1).permute(0,2,3,1).cpu().numpy()
                imS = ae.decode(zs).clamp(0,1).permute(0,2,3,1).cpu().numpy()
                fig, axes = plt.subplots(m, 3, figsize=(3*2.6, m*2.6))
                for j in range(m):
                    for c,(im,ttl) in enumerate([(gt[j],"target(GT)"),(imP[j],"plain prompt"),(imS[j],"subspace-CFG")]):
                        axes[j,c].imshow(np.clip(im,0,1)); axes[j,c].axis("off")
                        if j==0: axes[j,c].set_title(ttl,fontsize=9)
                fig.suptitle("③ online factor control: shape-ref A + color-ref B")
                fig.tight_layout(); fig.savefig(r"D:\Pi\runs\griddecode_diag\factor_guidance_128.png", dpi=120); plt.close(fig)
                print("saved factor_guidance_128.png")
            except Exception as e:
                print("panel fail", e)

    def m(key, k): return float(np.mean([x[k] for x in agg[key]]))
    out = {"res": args.res, "n_pairs": int(len(exp)), "seeds": args.seeds,
           "plain_full_prompt": {k: m("plain_full", k) for k in ("both","hue","shape")},
           "subspace_cfg": {k: m("subspace", k) for k in ("both","hue","shape")},
           "subspace_counter_subset": {"n_objs": cnt_n, "shape_acc": (cnt_ok/cnt_n if cnt_n else None)}}
    print(json.dumps(out, ensure_ascii=False, indent=2))
    json.dump(out, open(r"D:\Pi\runs\griddecode_diag\factor_guidance_128.json","w"), ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
