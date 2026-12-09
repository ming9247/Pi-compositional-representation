"""A2-CB 原生扩分辨率冒烟：在 128/256/512 各自数据上测
  (a) tokenizer 重建 PSNR（val）
  (b) tokenizer roundtrip G1(seen)/G2(heldout)（encode GT→decode→SceneJudge）
若 A2-CB 表示能撑更大画布，三者应都保持较高 PSNR 与 G2≈高。
用法： & $py scripts\diag_a2cb_scaling.py
"""
import sys, json
import numpy as np
import torch
sys.path.insert(0, r"D:\Pi")
from pi.utils.common import device
from pi.models.ae_registry import load_ae
from pi.data.multiobject import SceneJudge
from scripts.diag_probe import psnr_t, hf_ratio, Diag

PREP = r"D:\Pi\data\prepared"
RUNS = {
    128: r"D:\Pi\runs\shape_source\lumnorm\a2cb_ae.pt",
    256: r"D:\Pi\runs\m2\a2cb_256\a2cb_ae.pt",
    512: r"D:\Pi\runs\pi_transfer_diag\a2cb_512\a2cb_ae.pt",
}


def to_t(a, dev, res):
    X = torch.from_numpy(np.asarray(a)).permute(0, 3, 1, 2).float().to(dev)
    if X.max() > 1.5:
        X = X / 255.
    return X


@torch.no_grad()
def recon(ae, X, dev):
    out = []
    for i in range(0, X.shape[0], 8):
        out.append(ae.decode(ae.encode(X[i:i + 8])).float())
    return torch.cat(out, 0).clamp(0, 1)


def main():
    dev = device()
    diag = Diag("a2cb_scaling", r"D:\Pi\runs\griddecode_diag")
    rows = []
    print(f"{'res':>4} {'recon PSNR':>10} {'HFerr':>7} {'G1(rt seen)':>11} {'G2(rt heldout)':>14} {'cnt_shape':>9}")
    for res, path in RUNS.items():
        try:
            ae, kind, cfgd, mu, sd = load_ae(path, dev)
        except Exception as e:
            print(f"{res:>4}  LOAD ERR {e}")
            continue
        va = np.load(f"{PREP}\\mo2_{res}_val_imgs.npy")[:40]
        Xv = to_t(va, dev, res)
        diag.check(f"{res}.val", Xv)
        R = recon(ae, Xv, dev)
        p = psnr_t(R, Xv); hf = hf_ratio(R, Xv)
        judge = SceneJudge(res=res)
        seen = np.load(f"{PREP}\\mo2_{res}_test_seen_imgs.npy")
        seen_lab = np.load(f"{PREP}\\mo2_{res}_test_seen_labels.npy")
        ho = np.load(f"{PREP}\\mo2_{res}_test_heldout_imgs.npy")
        ho_lab = np.load(f"{PREP}\\mo2_{res}_test_heldout_labels.npy")
        which = np.load(f"{PREP}\\mo2_{res}_test_heldout_which.npy")
        Rs = recon(ae, to_t(seen, dev, res), dev).permute(0, 2, 3, 1).cpu().numpy()
        Rh = recon(ae, to_t(ho, dev, res), dev).permute(0, 2, 3, 1).cpu().numpy()
        g1 = judge.score(Rs, seen_lab)["both_acc"]
        sch = judge.score(Rh, ho_lab); g2 = sch["both_acc"]
        pr = sch["preds"]; shape_ok = n = 0
        for i in range(len(ho_lab)):
            j = int(which[i])
            if j == 0: ts, ps = int(ho_lab[i][1]), int(pr["left_shape"][i])
            else: ts, ps = int(ho_lab[i][3]), int(pr["right_shape"][i])
            shape_ok += int(ps == ts); n += 1
        rows.append(dict(res=res, recon_psnr=p, hf=hf, G1=float(g1), G2=float(g2), cnt_shape=shape_ok / n))
        print(f"{res:>4} {p:10.2f} {hf:7.3f} {g1:11.3f} {g2:14.3f} {shape_ok/n:9.3f}")
    json.dump(rows, open(r"D:\Pi\runs\griddecode_diag\a2cb_scaling.json", "w"), ensure_ascii=False, indent=2)
    print("\n" + diag.summary())
    print("saved runs/griddecode_diag/a2cb_scaling.json")


if __name__ == "__main__":
    main()
