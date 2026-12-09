"""①：生成端因子组合 —— 用 A2-CB 生成器采样 token，再做因子移植，验证"组合式可控生成"。
从两个**分布内(canonical)**样本 A、B 采样 token，拼 [A 形状因子 μ,σ,h_s | B 颜色因子 h_c] 解码，
期望 = (B 的 hue, A 的 shape)。当该组合 (hue,shape) 属 held-out counter 时，检验能否"由分布内零件合成未见组合"。
用法： & $py scripts\exp_factor_compose_gen.py
"""
import sys, json, argparse
import numpy as np
import torch
sys.path.insert(0, r"D:\Pi")
from pi.utils.common import device, set_seed
from pi.data.multiobject import SceneJudge, render_text_mo
from pi.data.multiobject_v2 import counter_pairs
from scripts.eval_multiobject_res import load_ae_models
from scripts.sample import sample

PREP = r"D:\Pi\data\prepared"
GEN = r"D:\Pi\runs\pi_adapt\piG0_s0\gen.pt"
AE = r"D:\Pi\runs\factorization\tokenizers\a2cb\a2cb_ae.pt"


def acc_vs(preds, exp):
    lh = preds["left_hue"] == exp[:, 0]; ls = preds["left_shape"] == exp[:, 1]
    rh = preds["right_hue"] == exp[:, 2]; rs = preds["right_shape"] == exp[:, 3]
    L = lh & ls; R = rh & rs
    return dict(both=float((L & R).mean()), left=float(L.mean()), right=float(R.mean()),
                hue=float((lh.mean() + rh.mean()) / 2), shape=float((ls.mean() + rs.mean()) / 2),
                L=L, R=R)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", default=GEN)
    ap.add_argument("--ae", default=AE)
    ap.add_argument("--res", type=int, default=128)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--cfg", type=float, default=3.0)
    args = ap.parse_args()
    set_seed(0); dev = device()
    ae, model, vocab, mu_s, sd_s, dcfg, kind = load_ae_models(args.gen, args.ae, dev)
    print(f"[gen] kind={kind} n_slots={dcfg.n_slots} prim_dim={dcfg.prim_dim}", flush=True)
    judge = SceneJudge(res=args.res)
    cnt = set(counter_pairs(2))

    lab = np.load(f"{PREP}\\mo2_{args.res}_test_seen_labels.npy")   # canonical 分布内
    rng = np.random.default_rng(0)
    perm = rng.permutation(len(lab))
    A_lab = lab; B_lab = lab[perm]                                 # 打乱配对
    textsA = [render_text_mo(l, 0.0, None) for l in A_lab]
    textsB = [render_text_mo(l, 0.0, None) for l in B_lab]
    exp = np.stack([B_lab[:, 0], A_lab[:, 1], B_lab[:, 2], A_lab[:, 3], A_lab[:, 4], A_lab[:, 5]], 1)

    aggA, aggC = [], []
    cnt_ok = cnt_n = 0
    for s in args.seeds:
        zA = sample(model, vocab, textsA, mu_s, sd_s, dev, steps=args.steps, cfg_scale=args.cfg, seed=int(s))
        zB = sample(model, vocab, textsB, mu_s, sd_s, dev, steps=args.steps, cfg_scale=args.cfg, seed=int(s))
        # 生成 A 的身份准确率（应 ~G1）
        imgA = ae.decode(zA).clamp(0, 1).permute(0, 2, 3, 1).cpu().numpy()
        aggA.append(acc_vs(judge.score(imgA, A_lab)["preds"], A_lab))
        # 因子移植：A 形状(μ,σ,h_s = [:, :12]) + B 颜色(h_c = [:, 12:])
        comp = torch.cat([zA[..., :12], zB[..., 12:]], dim=-1)
        imgC = ae.decode(comp).clamp(0, 1).permute(0, 2, 3, 1).cpu().numpy()
        accC = acc_vs(judge.score(imgC, exp)["preds"], exp)
        aggC.append(accC)
        for i in range(len(exp)):
            for side in ("left", "right"):
                base = 0 if side == "left" else 2
                if (int(exp[i][base]), int(exp[i][base + 1])) in cnt:
                    cnt_n += 1; cnt_ok += int((accC["L"] if side == "left" else accC["R"])[i])
        # 保存一张面板（首个种子前 4 对）
        if s == args.seeds[0]:
            try:
                import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
                m = min(4, len(exp))
                fig, axes = plt.subplots(m, 3, figsize=(3 * 2.6, m * 2.6))
                for j in range(m):
                    for c, (im, ttl) in enumerate([(imgA[j], "gen A(shape)"), (ae.decode(zB[j:j+1]).clamp(0,1).permute(0,2,3,1).cpu().numpy()[0], "gen B(color)"), (imgC[j], "A_shape+B_color")]):
                        axes[j, c].imshow(np.clip(im, 0, 1)); axes[j, c].axis("off")
                        if j == 0: axes[j, c].set_title(ttl, fontsize=9)
                fig.suptitle("GEN factor transplant: shape(genA)+color(genB)")
                fig.tight_layout(); fig.savefig(r"D:\Pi\runs\griddecode_diag\factor_compose_gen_128.png", dpi=120); plt.close(fig)
                print("saved factor_compose_gen_128.png")
            except Exception as e:
                print("panel fail", e)

    def mean(agg, key): return float(np.mean([a[key] for a in agg]))
    out = {
        "res": args.res, "gen": args.gen, "n_pairs": int(len(exp)), "seeds": args.seeds,
        "genA_identity": {k: mean(aggA, k) for k in ("both", "hue", "shape")},
        "compose_shapeA_colorB": {k: mean(aggC, k) for k in ("both", "left", "right", "hue", "shape")},
        "counter_subset": {"n_objs": cnt_n, "shape_acc": (cnt_ok / cnt_n if cnt_n else None)},
    }
    print(json.dumps(out, ensure_ascii=False, indent=2))
    json.dump(out, open(r"D:\Pi\runs\griddecode_diag\factor_compose_gen_128.json", "w"), ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
