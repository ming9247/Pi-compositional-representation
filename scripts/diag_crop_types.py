"""根因诊断（数据驱动、同分布）：在真实 mo2_128 val 上滑 64² 窗，按"物体像素是否
触到窗边"自动分成三类，分别测 per-tile tokenizer 重建保真：
  · bg    : 窗内几乎没有物体像素
  · whole : 窗内含物体，但物体不触窗边（完整物体落在窗内）
  · cut   : 窗内物体触到窗边（被切开 / 只看到一部分）
这直接回答：per-tile tokenizer 的低保真是"被切物体"造成的，还是"crop 本身普遍难"。
"""
import sys, argparse
import numpy as np
import torch
sys.path.insert(0, r"D:\Pi")
from pi.utils.common import device
from pi.data.multiobject import background_map
from scripts.tiled_tok import load_tok
from scripts.diag_probe import psnr_t, hf_ratio, Diag


@torch.no_grad()
def eval_on(enc, dec, X):
    outs = []
    for i in range(0, X.shape[0], 128):
        outs.append(dec(enc(X[i:i + 128])).float())
    R = torch.cat(outs, 0)
    return R, psnr_t(R, X), hf_ratio(R, X)


def save_panel(kind, X, R, path):
    try:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        n = min(6, X.shape[0])
        fig, axes = plt.subplots(2, n, figsize=(2 * n, 4))
        for j in range(n):
            gt = np.clip(X[j].detach().cpu().permute(1, 2, 0).numpy(), 0, 1)
            rc = np.clip(R[j].detach().cpu().permute(1, 2, 0).numpy(), 0, 1)
            axes[0, j].imshow(gt); axes[0, j].axis("off"); axes[0, j].set_title(f"GT[{j}]", fontsize=8)
            axes[1, j].imshow(rc); axes[1, j].axis("off"); axes[1, j].set_title("recon", fontsize=8)
        fig.suptitle(f"{kind}: GT(top) vs recon(bottom)")
        fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)
    except Exception as e:
        print("panel fail", e)


def collect(res=128, stride=16, cap=96, seed=0):
    imgs = np.load(rf"D:\Pi\data\prepared\mo2_{res}_val_imgs.npy")
    if imgs.dtype != np.uint8:
        imgs = (imgs * 255).astype(np.uint8)
    bg = background_map(res)
    buckets = {"bg": [], "whole": [], "cut": []}
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(imgs))
    for i in order:
        img = imgs[i].astype(np.float32) / 255.0
        obj = (np.abs(img - bg).max(-1) > 0.03)
        for r in range(0, res - 64 + 1, stride):
            for c in range(0, res - 64 + 1, stride):
                o = obj[r:r + 64, c:c + 64]
                frac = o.mean()
                if frac < 0.004:
                    kind = "bg"
                else:
                    touches = bool(o[0].any() or o[-1].any() or o[:, 0].any() or o[:, -1].any())
                    kind = "cut" if touches else "whole"
                if len(buckets[kind]) < cap:
                    buckets[kind].append((img[r:r + 64, c:c + 64] * 255).astype(np.uint8))
        if all(len(v) >= cap for v in buckets.values()):
            break
    return buckets


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tok", default=r"D:\Pi\runs\pi_transfer_diag\cropTok64\tokenizer.pt")
    args = ap.parse_args()
    dev = device()
    diag = Diag("crop_types", r"D:\Pi\runs\griddecode_diag")
    buckets = collect()
    toks = [("cropTok64", args.tok), ("mo2_full", r"D:\Pi\runs\tokenizer_mo2\tokenizer.pt")]
    rows = {}
    for tname, tpath in toks:
        enc, dec, KT, DIM = load_tok(tpath, dev, "func")
        print(f"\n== {tname} ({tpath.split(chr(92))[-1]}) KT={KT} ==")
        print(f"{'crop type':10s} {'n':>4s} {'PSNR':>7s} {'HFerr':>7s}  per-image[min/med/max]")
        rows[tname] = {}
        for kind in ["bg", "whole", "cut"]:
            if not buckets[kind]:
                print(f"{kind:10s} (none)"); continue
            arr = np.stack(buckets[kind]).astype(np.float32) / 255.0
            X = torch.from_numpy(arr).permute(0, 3, 1, 2).float().to(dev)
            diag.check(f"{tname}.{kind}.in", X)
            R, p, hf = eval_on(enc, dec, X)
            per = [psnr_t(R[i:i + 1], X[i:i + 1]) for i in range(X.shape[0])]
            rows[tname][kind] = dict(n=int(X.shape[0]), psnr=p, hf=hf,
                                     per_min=float(np.min(per)), per_med=float(np.median(per)), per_max=float(np.max(per)))
            print(f"{kind:10s} {X.shape[0]:>4d} {p:7.2f} {hf:7.2f}  [{np.min(per):.1f}/{np.median(per):.1f}/{np.max(per):.1f}]")
            save_panel(kind, X, R, rf"D:\Pi\runs\griddecode_diag\crop_panel_{tname}_{kind}.png")
    diag.event(kind="crop_types", rows=rows)
    print("\n" + diag.summary())
    diag.dump(r"D:\Pi\runs\griddecode_diag\crop_types.json")


if __name__ == "__main__":
    main()
