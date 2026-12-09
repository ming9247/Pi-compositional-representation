"""B：因子空间条件组合（factor transplant）——验证 A2-CB 的可组合性，为"采样器在因子空间组合"提供依据。

A2-CB token = [μ2, σ2, h_s8, h_c8]，解码 I = S(μ,σ,h_s)·C(h_c)+(1-S)·B。
  · 形状因子 = [μ,σ,h_s]（决定 occupancy 几何）
  · 颜色因子 = [h_c]（决定每槽颜色）
本实验：对一批场景对 (A,B)，拼 [A 形状因子] + [B 颜色因子] 解码，判级：
  期望 = (B 的 hue, A 的 shape)。看组合是否成立；并单独统计"组合出的 (hue,shape) 属 held-out counter"的那部分成功率
  （= 能否靠因子组合合成训练里没出现过的反组合）。

用法： & $py scripts\exp_factor_compose.py --res 128
"""
import sys, json, argparse
import numpy as np
import torch
sys.path.insert(0, r"D:\Pi")
from pi.utils.common import device
from pi.models.ae_registry import load_ae
from pi.data.multiobject import SceneJudge
from pi.data.multiobject_v2 import counter_pairs

PREP = r"D:\Pi\data\prepared"
AE = r"D:\Pi\runs\shape_source\lumnorm\a2cb_ae.pt"
HS = slice(4, 12)      # h_s
HC = slice(12, 20)     # h_c
SHAPE_FAC = slice(0, 12)   # mu,sigma,h_s


def to_t(a, dev):
    X = torch.from_numpy(np.asarray(a)).permute(0, 3, 1, 2).float().to(dev)
    return X / 255. if X.max() > 1.5 else X


@torch.no_grad()
def dec(ae, tok):
    out = []
    for i in range(0, tok.shape[0], 16):
        out.append(ae.decode(tok[i:i + 16]).float().clamp(0, 1).cpu())
    return torch.cat(out, 0).permute(0, 2, 3, 1).numpy()


def acc_vs(preds, exp_labels):
    lh = preds["left_hue"] == exp_labels[:, 0]; ls = preds["left_shape"] == exp_labels[:, 1]
    rh = preds["right_hue"] == exp_labels[:, 2]; rs = preds["right_shape"] == exp_labels[:, 3]
    left = lh & ls; right = rh & rs; both = left & right
    return dict(both=float(both.mean()), left=float(left.mean()), right=float(right.mean()),
                hue=float((lh.mean() + rh.mean()) / 2), shape=float((ls.mean() + rs.mean()) / 2),
                both_mask=both, left_mask=left, right_mask=right)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", type=int, default=128)
    args = ap.parse_args()
    dev = device()
    ae, kind, cfgd, mu, sd = load_ae(AE, dev)
    judge = SceneJudge(res=args.res)
    cnt = set(counter_pairs(2))

    A_img = np.load(f"{PREP}\\mo2_{args.res}_test_seen_imgs.npy")
    A_lab = np.load(f"{PREP}\\mo2_{args.res}_test_seen_labels.npy")
    B_img = np.load(f"{PREP}\\mo2_{args.res}_test_heldout_imgs.npy")
    B_lab = np.load(f"{PREP}\\mo2_{args.res}_test_heldout_labels.npy")
    n = min(len(A_img), len(B_img))
    A_img, A_lab, B_img, B_lab = A_img[:n], A_lab[:n], B_img[:n], B_lab[:n]

    tA = ae.encode(to_t(A_img, dev)); tB = ae.encode(to_t(B_img, dev))
    print("token shape", tuple(tA.shape), "| h_s", HS, "h_c", HC)

    # 身份重建（对照）
    recA = dec(ae, tA); recB = dec(ae, tB)
    idA = acc_vs(judge.score(recA, A_lab)["preds"], A_lab)

    # 组合1：A 形状 + B 颜色  → 期望 (B hue, A shape)
    comp_sA_cB = torch.cat([tA[..., SHAPE_FAC], tB[..., HC]], dim=-1)
    rec1 = dec(ae, comp_sA_cB)
    exp1 = np.stack([B_lab[:, 0], A_lab[:, 1], B_lab[:, 2], A_lab[:, 3], A_lab[:, 4], A_lab[:, 5]], 1)
    a1 = acc_vs(judge.score(rec1, exp1)["preds"], exp1)

    # 组合2：B 形状 + A 颜色  → 期望 (A hue, B shape)
    comp_sB_cA = torch.cat([tB[..., SHAPE_FAC], tA[..., HC]], dim=-1)
    rec2 = dec(ae, comp_sB_cA)
    exp2 = np.stack([A_lab[:, 0], B_lab[:, 1], A_lab[:, 2], B_lab[:, 3], B_lab[:, 4], B_lab[:, 5]], 1)
    a2 = acc_vs(judge.score(rec2, exp2)["preds"], exp2)

    # "组合出的 (hue,shape) 属 held-out counter" 的子集成功率（组合能否合成未见反组合）
    def counter_subset(exp_labels, acc, tag):
        # 每场景左右各一物体；对每个物体判断其 (hue,shape) 是否 counter，汇总
        ok = n_obj = 0
        for i in range(len(exp_labels)):
            for side in ("left", "right"):
                base = 0 if side == "left" else 2
                hs = (int(exp_labels[i][base]), int(exp_labels[i][base + 1]))
                if hs in cnt:
                    n_obj += 1
                    m = acc["left_mask"] if side == "left" else acc["right_mask"]
                    ok += int(m[i])
        return dict(tag=tag, n_counter_objs=n_obj, counter_shape_acc=(ok / n_obj if n_obj else None))
    sub1 = counter_subset(exp1, a1, "shapeA+colorB")
    sub2 = counter_subset(exp2, a2, "shapeB+colorA")

    out = {
        "res": args.res, "n_pairs": int(n),
        "identity_seen": {k: idA[k] for k in ("both", "hue", "shape")},
        "compose_shapeA_colorB": {k: a1[k] for k in ("both", "left", "right", "hue", "shape")},
        "compose_shapeB_colorA": {k: a2[k] for k in ("both", "left", "right", "hue", "shape")},
        "counter_subset": [sub1, sub2],
    }
    print(json.dumps(out, ensure_ascii=False, indent=2))
    json.dump(out, open(r"D:\Pi\runs\griddecode_diag\factor_compose_128.json", "w"), ensure_ascii=False, indent=2)

    # panel: A / B / reconA / compose(shapeA+colorB)
    try:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        m = min(4, n)
        fig, axes = plt.subplots(m, 4, figsize=(4 * 2.6, m * 2.6))
        for j in range(m):
            for c, (im, ttl) in enumerate([(A_img[j], "A(shape src)"), (B_img[j], "B(color src)"),
                                           (recA[j], "recon A"), (rec1[j], "A_shape+B_color")]):
                im_ = im.astype(np.float32) / 255. if im.dtype == np.uint8 else im
                axes[j, c].imshow(np.clip(im_, 0, 1)); axes[j, c].axis("off")
                if j == 0: axes[j, c].set_title(ttl, fontsize=9)
        fig.suptitle("A2-CB factor transplant: shape(A) + color(B)")
        fig.tight_layout(); fig.savefig(r"D:\Pi\runs\griddecode_diag\factor_compose_128.png", dpi=120); plt.close(fig)
        print("saved factor_compose_128.png")
    except Exception as e:
        print("panel fail", e)


if __name__ == "__main__":
    main()
