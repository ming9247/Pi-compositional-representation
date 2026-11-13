"""Phase-0：在去重后的真留出 split 上重评 A 轮旧 ckpt（以及 v=0 / 高斯参照）。

用法：
  & D:\\Pi\\.venv\\Scripts\\python.exe -u scripts\\phase0_val_ckpts.py
输出：runs/_phase0/old_ckpt_val.json + markdown 表。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from pi.models.arms_v2 import ArmConfig, build_arm  # noqa: E402
from pi.models.latent_patch import patchify  # noqa: E402


def gain(lam, t):
    return (t * lam - (1 - t)) / (t * t * lam + (1 - t) ** 2)


@torch.no_grad()
def protocol_val(pred, z1, emb, mask, dev, seed=20240101):
    g = torch.Generator(device=dev).manual_seed(seed)
    tot = cnt = 0.0
    for s in range(0, z1.shape[0], 64):
        b = z1[s:s + 64]; n = b.shape[0]
        z0 = torch.randn(b.shape, device=dev, generator=g)
        t = torch.rand(n, device=dev, generator=g).clamp(1e-3, 1 - 1e-3)
        zt = (1 - t[:, None, None]) * z0 + t[:, None, None] * b
        v = pred(zt, t, s, n)
        tot += float(((v - (b - z0)) ** 2).mean()) * n; cnt += n
    return tot / max(cnt, 1)


class SharedGauss:
    """约 2 千参数的共享协方差高斯（64×64 协方差 + 64 维均值）。"""
    def __init__(self, T, dev):
        X = T.reshape(-1, T.shape[-1])
        self.mu = X.mean(0, keepdim=True).to(dev)
        C = torch.cov((X.cpu() - self.mu.cpu()).t())
        lam, V = torch.linalg.eigh(C)
        self.lam, self.V = lam.clamp_min(1e-6).to(dev), V.to(dev)

    def __call__(self, zt, t, *a):
        x = zt - t[:, None, None] * self.mu
        c = x @ self.V
        return (c * gain(self.lam[None, None], t[:, None, None])) @ self.V.t() + self.mu


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=r"D:\Pi\runs\real\guofeng1529\latents.npy")
    ap.add_argument("--split", default=r"D:\Pi\runs\real\guofeng1529\split_v2.json")
    ap.add_argument("--text_npz", default=r"D:\Pi\runs\real\guofeng1529\text_emb.npz")
    ap.add_argument("--runs", default="pi_s0,pi_v2a_s1,pi_v2b_s0,dit_s0,mmdit_s0")
    ap.add_argument("--out", default=r"D:\Pi\runs\_phase0\old_ckpt_val.json")
    args = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    man = json.load(open(os.path.join(os.path.dirname(args.data), "manifest.json"), encoding="utf-8"))
    cmean = torch.tensor(man["latent_channel_mean"]).view(1, 4, 1, 1)
    cstd = torch.tensor(man["latent_channel_std"]).view(1, 4, 1, 1)
    L = torch.from_numpy(np.load(args.data)).float()
    Tok = patchify((L - cmean) / cstd)
    sp = json.load(open(args.split, encoding="utf-8"))
    tr = sp["train"]; va = sp["val"]
    z = np.load(args.text_npz)
    EMB = torch.from_numpy(z["emb"]).float(); MASK = torch.from_numpy(z["mask"])
    z1 = Tok[va].to(dev); emb = EMB[va].to(dev); msk = MASK[va].to(dev)

    res = {"split": args.split, "n_train": len(tr), "n_val": len(va), "arms": {}}
    # v=0
    res["arms"]["v0"] = protocol_val(lambda zt, t, s, n: torch.zeros_like(zt), z1, emb, msk, dev)
    # 高斯
    gp = SharedGauss(Tok[tr].to(dev), dev)
    res["arms"]["gauss_shared"] = protocol_val(gp, z1, emb, msk, dev)
    print(f"[ref] v0={res['arms']['v0']:.4f} gauss={res['arms']['gauss_shared']:.4f}", flush=True)

    for run in [x.strip() for x in args.runs.split(",") if x.strip()]:
        ck = torch.load(rf"D:\Pi\runs\_full\{run}\model.pt", map_location="cpu", weights_only=False)
        m = build_arm(ck["args"]["arm"], ArmConfig(**ck["cfg"])).to(dev).eval()
        m.load_state_dict(ck["model"])
        val = protocol_val(
            lambda zt, t, s, n, m=m: m(zt, t, emb[s:s + n], text_mask=msk[s:s + n]).float(),
            z1, emb, msk, dev)
        res["arms"][run] = val
        print(f"[{run}] true-holdout val = {val:.4f}", flush=True)
        del m
        torch.cuda.empty_cache()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(res, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("\n| arm | true-holdout val ↓ |")
    print("|---|---|")
    for k, v in res["arms"].items():
        print(f"| {k} | {v:.4f} |")


if __name__ == "__main__":
    main()
