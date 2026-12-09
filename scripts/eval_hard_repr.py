"""mo2h 难任务上的**表征级探针**（不训生成器）：直接比各 tokenizer 的
  - 重建 PSNR
  - occupancy S 的 IoU（vs 全前景）
  - roundtrip G1 / G2（encode→decode 后 HardJudge；G2=counter 留出组合能否被忠实表示）
  - counter 物体 shape 保真（roundtrip）

用法：
  & D:\Pi\.venv\Scripts\python.exe scripts\eval_hard_repr.py --prefix mo2hb ^
      --aes mask=...a2cb_ae.pt lumnorm=... leaky=... --outdir runs/ec_hardcal/repr
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, r"D:\Pi")
from pi.data.multiobject import background_map  # noqa: E402
from pi.data.multiobject_hard import HardJudge  # noqa: E402
from pi.models.ae_registry import load_ae  # noqa: E402
from pi.models.factorized_tokenizer import foreground_mask  # noqa: E402
from pi.models.patch_ae import psnr  # noqa: E402
from pi.utils.common import device  # noqa: E402

PREP = r"D:\Pi\data\prepared"


def to_t(x, dev):
    a = np.asarray(x)
    if a.max() > 1.5:
        a = a.astype(np.float32) / 255.0
    return torch.from_numpy(a).permute(0, 3, 1, 2).float().to(dev)


def decomp_counter(sc, ho_lab, which):
    from pi.data.multiobject_v2 import canonical_pairs
    can = {}
    for h, s in canonical_pairs(2):
        can.setdefault(h, set()).add(s)
    hue_ok = shape_ok = 0
    n = 0
    for i in range(len(ho_lab)):
        pr = sc["preds"]; j = int(which[i])
        if j == 0:
            th, ts = int(ho_lab[i][0]), int(ho_lab[i][1]); ph, ps = int(pr["left_hue"][i]), int(pr["left_shape"][i])
        else:
            th, ts = int(ho_lab[i][2]), int(ho_lab[i][3]); ph, ps = int(pr["right_hue"][i]), int(pr["right_shape"][i])
        hue_ok += int(ph == th); shape_ok += int(ps == ts); n += 1
    f = lambda a: float(a / n) if n else float("nan")
    return {"hue_acc": f(hue_ok), "shape_acc": f(shape_ok)}


@torch.no_grad()
def run_one(ae, dev, seen, seen_lab, ho, ho_lab, which, jseen, jho, bg_t, res):
    def enc_dec(x):
        X = to_t(x, dev)
        rec = ae.decode(ae.encode(X)).clamp(0, 1)
        return rec
    rec_s = enc_dec(seen); rec_h = enc_dec(ho)
    ps = float(psnr(rec_s, to_t(seen, dev)))
    # S IoU (all foreground)
    def s_iou(x):
        X = to_t(x, dev)
        S = ae.decode_mask(ae.encode(X)).clamp(0, 1)
        fg = foreground_mask(X, bg_t, thr=0.06)
        inter = (S * fg).sum().item(); uni = ((S > 0.5) | (fg > 0.5)).sum().item()
        return inter / max(uni, 1)
    iou = float(s_iou(seen))
    sc_s = jseen.score(rec_s.permute(0, 2, 3, 1).cpu().numpy(), seen_lab)
    sc_h = jho.score(rec_h.permute(0, 2, 3, 1).cpu().numpy(), ho_lab)
    d = decomp_counter(sc_h, ho_lab, which)
    return {"psnr": ps, "S_IoU": iou, "rt_G1": float(sc_s["both_acc"]),
            "rt_G2": float(sc_h["both_acc"]), "rt_counter_hue": d["hue_acc"],
            "rt_counter_shape": d["shape_acc"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", default="mo2hb")
    ap.add_argument("--aes", nargs="+", required=True, help="name=path ...")
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--res", type=int, default=64)
    args = ap.parse_args()
    dev = device(); os.makedirs(args.outdir, exist_ok=True); p = args.prefix
    seen = np.load(os.path.join(PREP, f"{p}_test_seen_imgs.npy"))
    seen_lab = np.load(os.path.join(PREP, f"{p}_test_seen_labels.npy"))
    ho = np.load(os.path.join(PREP, f"{p}_test_heldout_imgs.npy"))
    ho_lab = np.load(os.path.join(PREP, f"{p}_test_heldout_labels.npy"))
    which = np.load(os.path.join(PREP, f"{p}_test_heldout_which.npy"))
    meta_s = json.load(open(os.path.join(PREP, f"{p}_meta_test_seen.json")))
    meta_h = json.load(open(os.path.join(PREP, f"{p}_meta_test_heldout.json")))
    jseen = HardJudge(meta_s, res=args.res); jho = HardJudge(meta_h, res=args.res)
    bg_t = torch.from_numpy(background_map(args.res)).permute(2, 0, 1)[None].float().to(dev)

    rows = []
    print(f"{'name':10s} {'psnr':>6s} {'S_IoU':>6s} {'rt_G1':>6s} {'rt_G2':>6s} {'cntShape':>8s}")
    for spec in args.aes:
        name, path = spec.split("=", 1)
        ae, kind, cfg, mu, sd = load_ae(path, dev); ae.eval()
        r = run_one(ae, dev, seen, seen_lab, ho, ho_lab, which, jseen, jho, bg_t, args.res)
        r["name"] = name; r["ae"] = path; rows.append(r)
        print(f"{name:10s} {r['psnr']:6.2f} {r['S_IoU']:6.3f} {r['rt_G1']:6.3f} {r['rt_G2']:6.3f} {r['rt_counter_shape']:8.3f}")
    json.dump(rows, open(os.path.join(args.outdir, "repr_probe.json"), "w"), ensure_ascii=False, indent=2)
    print("saved", os.path.join(args.outdir, "repr_probe.json"))


if __name__ == "__main__":
    main()
