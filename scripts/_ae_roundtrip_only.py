"""仅测 AE roundtrip 保真（不需要生成器）：真实 heldout counter 图 encode→decode 后判级。

用于 AE 训练后立刻检验"形状保真"是否达标（目标 counter_shape≈0.95）。
输出 json：{ae,kind,val_psnr, seen_both, heldout_both, heldout_counter_shape, heldout_psnr}
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, r"D:\Pi")
from pi.data.multiobject import SceneJudge  # noqa: E402
from pi.models.ae_registry import load_ae  # noqa: E402
from pi.models.patch_ae import psnr  # noqa: E402
from pi.utils.common import device  # noqa: E402
from scripts.p2_b2_eval import counter_decomp  # noqa: E402


@torch.no_grad()
def ae_roundtrip(ae, imgs, dev):
    x = np.asarray(imgs)
    if x.max() > 1.5:
        x = x.astype(np.float32) / 255.0
    X = torch.from_numpy(x).permute(0, 3, 1, 2).float().to(dev)
    rec = ae.decode(ae.encode(X)).clamp(0, 1).permute(0, 2, 3, 1).cpu().numpy()
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ae", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--prefix", default="mo2")
    args = ap.parse_args()
    dev = device()
    prep = r"D:\Pi\data\prepared"
    imgs = {s: np.load(os.path.join(prep, f"{args.prefix}_test_{s}_imgs.npy")) for s in ("seen", "heldout")}
    labs = {s: np.load(os.path.join(prep, f"{args.prefix}_test_{s}_labels.npy")) for s in ("seen", "heldout")}
    which = np.load(os.path.join(prep, f"{args.prefix}_test_heldout_which.npy"))
    ae, kind, cfg, mu_s, sd_s = load_ae(args.ae, dev)
    judge = SceneJudge(64)
    out = {"ae": args.ae, "kind": kind}
    for s in ("seen", "heldout"):
        rt = ae_roundtrip(ae, imgs[s], dev)
        sc = judge.score(rt, labs[s])
        out[f"{s}_both"] = float(sc["both_acc"])
        if s == "heldout":
            d = counter_decomp(sc["preds"], labs[s], which)
            out["heldout_counter_shape"] = float(d["hue_acc"]) if False else float(d["shape_acc"])
            out["heldout_counter_hue"] = float(d["hue_acc"])
            out["heldout_psnr"] = float(psnr(torch.from_numpy(rt).permute(0, 3, 1, 2),
                                             torch.from_numpy(imgs[s]).permute(0, 3, 1, 2).float() / 255.0))
    print(json.dumps(out, ensure_ascii=False, indent=2))
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
