"""A2-CB shape_source 消融评测（tokenizer 级，不需生成器）：
  - 重建 PSNR（val）
  - roundtrip G1：encode→decode 后 SceneJudge 判级（seen / heldout both_acc）
  - 颜色泄漏探针：h_s → 线性分类预测 hue（chance=0.1；越高=越泄漏颜色）
  - 形状探针：h_s → 预测 shape（越高=结构信息在 h_s 里）
用法（.venv）：
  & D:\Pi\.venv\Scripts\python.exe scripts\eval_a2cb_shape_source.py --ae <ae.pt> --out <json>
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
from pi.models.ae_registry import load_ae  # noqa: E402
from pi.models.patch_ae import psnr  # noqa: E402
from pi.utils.common import device  # noqa: E402
from scripts.p2_b2_eval import counter_decomp  # noqa: E402

PREP = r"D:\Pi\data\prepared"


def to_tensor(imgs, dev):
    x = np.asarray(imgs)
    if x.max() > 1.5:
        x = x.astype(np.float32) / 255.0
    return torch.from_numpy(x).permute(0, 3, 1, 2).float().to(dev)


@torch.no_grad()
def roundtrip(ae, imgs, dev):
    X = to_tensor(imgs, dev)
    rec = ae.decode(ae.encode(X)).clamp(0, 1)
    return rec.permute(0, 2, 3, 1).cpu().numpy()


@torch.no_grad()
def h_s_features(ae, imgs, dev):
    X = to_tensor(imgs, dev)
    p = ae.encode_parts(X)
    hs = p["h_s"]                                    # (B,K,h_dim)
    return hs.mean(dim=1).float().cpu().numpy()      # pool over slots


def linear_probe(feat, y, n_cls):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    from sklearn.model_selection import cross_val_score
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    n = len(y)
    cv = min(5, n_cls and n)
    try:
        sc = cross_val_score(clf, feat, y, cv=4)
        return float(sc.mean())
    except Exception:
        clf.fit(feat, y)
        return float(clf.score(feat, y))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ae", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--prefix", default="mo2_128")
    ap.add_argument("--res", type=int, default=128)
    args = ap.parse_args()
    dev = device()
    ae, kind, cfg, mu_s, sd_s = load_ae(args.ae, dev)
    ae.eval()

    out = {"ae": args.ae, "kind": kind, "shape_source": cfg.get("shape_source") if isinstance(cfg, dict) else None}

    # PSNR on val
    val = np.load(os.path.join(PREP, f"{args.prefix}_val_imgs.npy"))
    with torch.no_grad():
        Xv = to_tensor(val, dev)
        recv = ae.decode(ae.encode(Xv)).clamp(0, 1)
        out["val_psnr"] = float(psnr(recv, Xv))

    # roundtrip G1 (SceneJudge)
    judge = SceneJudge(args.res)
    for s in ("seen", "heldout"):
        imgs = np.load(os.path.join(PREP, f"{args.prefix}_test_{s}_imgs.npy"))
        labs = np.load(os.path.join(PREP, f"{args.prefix}_test_{s}_labels.npy"))
        rt = roundtrip(ae, imgs, dev)
        sc = judge.score(rt, labs)
        out[f"rt_{s}_both"] = float(sc["both_acc"])
        if s == "heldout":
            which = np.load(os.path.join(PREP, f"{args.prefix}_test_heldout_which.npy"))
            d = counter_decomp(sc["preds"], labs, which)
            out["rt_heldout_counter_shape"] = float(d["shape_acc"])
            out["rt_heldout_counter_hue"] = float(d["hue_acc"])

    # probes on train h_s
    tr = np.load(os.path.join(PREP, f"{args.prefix}_train_imgs.npy"))
    lab = np.load(os.path.join(PREP, f"{args.prefix}_train_labels.npy"))   # [lh,ls,rh,rs,scale,orient]
    feat = h_s_features(ae, tr, dev)
    out["hue_probe_left"] = linear_probe(feat, lab[:, 0], 10)
    out["hue_probe_right"] = linear_probe(feat, lab[:, 2], 10)
    out["hue_probe"] = 0.5 * (out["hue_probe_left"] + out["hue_probe_right"])   # chance 0.1
    out["shape_probe_left"] = linear_probe(feat, lab[:, 1], 4)
    out["shape_probe_right"] = linear_probe(feat, lab[:, 3], 4)
    out["shape_probe"] = 0.5 * (out["shape_probe_left"] + out["shape_probe_right"])  # chance 0.25

    print(json.dumps(out, ensure_ascii=False, indent=2), flush=True)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(out, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
