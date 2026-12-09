"""π-T 迁移诊断：为什么函数基元表征 64² 有效、128² 失效。
对每个 tokenizer 直接测（不需生成器）：
  - 重建 PSNR（test_seen）
  - roundtrip G1（seen）/ G2（heldout counter）——encode→decode 后 SceneJudge
  - 高频误差比：||err_HF||² / ||target_HF||²（err=recon-target；HF=减去低通 5x5 均值）
用法：
  & D:\Pi\.venv\Scripts\python.exe scripts\diag_pi_transfer.py
"""
import json
import os
import sys

import argparse
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, r"D:\Pi")
from pi.data.multiobject import SceneJudge  # noqa: E402
from pi.models.ae_registry import load_ae  # noqa: E402
from pi.models.func_tokenizer import FuncConfig, FuncTokenizer  # noqa: E402
from pi.models.patch_ae import psnr  # noqa: E402
from pi.utils.common import device  # noqa: E402

PREP = r"D:\Pi\data\prepared"
PREFIX = {64: "mo2", 128: "mo2_128", 256: "mo2_256"}


def load_spec(spec, dev):
    name, rest = spec.split("=", 1)
    typ, path = rest.split(":", 1)
    if typ == "func":
        ck = torch.load(path, map_location="cpu", weights_only=False)
        cfg = FuncConfig(**ck["cfg"])
        m = FuncTokenizer(cfg).to(dev); m.load_state_dict(ck["model"]); m.eval()
        return name, "func", m, int(cfg.image_size)
    else:
        ae, kind, cfg, mu, sd = load_ae(path, dev)
        return name, "ae", ae, int(cfg.get("image_size", cfg.get("res", 128)))


def to_t(x, dev):
    a = np.asarray(x)
    if a.max() > 1.5:
        a = a.astype(np.float32) / 255.0
    return torch.from_numpy(a).permute(0, 3, 1, 2).float().to(dev)


def grid_flat(n, dev):
    ys, xs = torch.meshgrid(torch.linspace(-1, 1, n, device=dev), torch.linspace(-1, 1, n, device=dev), indexing="ij")
    return torch.stack([xs.reshape(-1), ys.reshape(-1)], dim=-1)


@torch.no_grad()
def recon(typ, m, x, res, dev):
    X = to_t(x, dev)
    if typ == "func":
        g = grid_flat(res, dev)[None].expand(X.shape[0], -1, -1)
        rgb, _, _ = m(X, xy=g, k=m.cfg.n_slots)
        return rgb.float().reshape(-1, res, res, 3).permute(0, 3, 1, 2)
    return m.decode(m.encode(X)).float()


def hf_ratio(rec, tgt):
    """高频误差 / 高频信号。"""
    low = lambda z: F.avg_pool2d(z, 5, 1, 2)
    rec_hf = rec - low(rec); tgt_hf = tgt - low(tgt)
    err_hf = rec_hf - tgt_hf
    return float((err_hf ** 2).mean() / (tgt_hf ** 2).mean().clamp_min(1e-8))


@torch.no_grad()
def main():
    dev = device()
    ap = argparse.ArgumentParser()
    ap.add_argument("--specs", nargs="+", default=None, help="name=type:path ...")
    ap.add_argument("--out", default=r"D:\Pi\runs\pi_transfer_diag\diag_existing.json")
    args = ap.parse_args()
    specs = args.specs or [
        "piT64=func:" + r"D:\Pi\runs\tokenizer_mo2\tokenizer.pt",
        "piT128=func:" + r"D:\Pi\runs\controlled_bench\tokenizers\128\pi_t\tokenizer.pt",
        "piT256=func:" + r"D:\Pi\runs\controlled_bench\tokenizers\256\pi_t\tokenizer.pt",
        "patch128=ae:" + r"D:\Pi\runs\controlled_bench\tokenizers\128\patch\patch_ae.pt",
        "tvae128=ae:" + r"D:\Pi\runs\controlled_bench\tokenizers\128\tvae\tvae_ae.pt",
    ]
    rows = []
    print(f"{'name':9s} {'res':>4s} {'PSNR':>6s} {'rt_seen':>7s} {'rt_G2(counter)':>14s} {'cntHue':>6s} {'cntShape':>8s} {'HFerr':>6s}")
    for sp in specs:
        name, typ, m, res = load_spec(sp, dev)
        pre = PREFIX.get(res, f"mo2_{res}")
        seen = np.load(os.path.join(PREP, f"{pre}_test_seen_imgs.npy"))
        seen_lab = np.load(os.path.join(PREP, f"{pre}_test_seen_labels.npy"))
        ho = np.load(os.path.join(PREP, f"{pre}_test_heldout_imgs.npy"))
        ho_lab = np.load(os.path.join(PREP, f"{pre}_test_heldout_labels.npy"))
        which = np.load(os.path.join(PREP, f"{pre}_test_heldout_which.npy"))
        judge = SceneJudge(res=res)
        rec_s = recon(typ, m, seen, res, dev); rec_h = recon(typ, m, ho, res, dev)
        ps = float(psnr(rec_s, to_t(seen, dev)))
        sc_s = judge.score(rec_s.permute(0, 2, 3, 1).cpu().numpy(), seen_lab)
        sc_h = judge.score(rec_h.permute(0, 2, 3, 1).cpu().numpy(), ho_lab)
        # counter decompose
        hue_ok = shape_ok = n = 0
        for i in range(len(ho_lab)):
            pr = sc_h["preds"]; j = int(which[i])
            if j == 0:
                th, ts = int(ho_lab[i][0]), int(ho_lab[i][1]); ph, ps2 = int(pr["left_hue"][i]), int(pr["left_shape"][i])
            else:
                th, ts = int(ho_lab[i][2]), int(ho_lab[i][3]); ph, ps2 = int(pr["right_hue"][i]), int(pr["right_shape"][i])
            hue_ok += int(ph == th); shape_ok += int(ps2 == ts); n += 1
        hf = hf_ratio(rec_s, to_t(seen, dev))
        rows.append(dict(name=name, res=res, psnr=ps, rt_seen=float(sc_s["both_acc"]),
                         rt_G2=float(sc_h["both_acc"]), cnt_hue=hue_ok / n, cnt_shape=shape_ok / n, hf_ratio=hf))
        print(f"{name:9s} {res:>4d} {ps:6.2f} {sc_s['both_acc']:>7.3f} {sc_h['both_acc']:>14.3f} "
              f"{hue_ok/n:>6.3f} {shape_ok/n:>8.3f} {hf:>6.2f}")
    os.makedirs(r"D:\Pi\runs\pi_transfer_diag", exist_ok=True)
    json.dump(rows, open(args.out, "w"), ensure_ascii=False, indent=2)
    print("saved", args.out)


if __name__ == "__main__":
    main()
