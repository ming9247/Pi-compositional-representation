"""qwen15k reference baselines for val flow-loss: v=0 (analytic 2.0) and shared-covariance Gaussian.

Mirrors runs/_diag43/gauss_breakdown.py but on the qwen15k split. CPU only (cheap), so it does not
compete with the training job for GPU memory. Output: runs/_qwen15k/reference_gauss.json
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pi.models.latent_patch import patchify  # noqa: E402

ROOT = r"D:\Pi\runs\real\qwen15k"
OUT = r"D:\Pi\runs\_qwen15k\reference_gauss.json"


def gain(lam, t):
    return (t * lam - (1 - t)) / (t * t * lam + (1 - t) ** 2)


def main():
    man = json.load(open(os.path.join(ROOT, "manifest.json"), encoding="utf-8"))
    L = torch.from_numpy(np.load(os.path.join(ROOT, "latents.npy"))).float()
    cm = torch.tensor(man["latent_channel_mean"]).view(1, 4, 1, 1)
    cs = torch.tensor(man["latent_channel_std"]).view(1, 4, 1, 1)
    Tok = patchify((L - cm) / cs).reshape(-1, 64, 64)
    sp = json.load(open(os.path.join(ROOT, "split_v2.json"), encoding="utf-8"))
    tr = torch.tensor(sp["train"], dtype=torch.long)
    va = torch.tensor(sp["val"], dtype=torch.long)

    X = Tok[tr].reshape(-1, 64)
    mu = X.mean(0, keepdim=True)
    C = torch.cov((X - mu).t())
    lam, V = torch.linalg.eigh(C)
    lam = lam.clamp_min(1e-6)

    @torch.no_grad()
    def flow_loss(idx, seed=20240101, val_batch=32):
        z1 = Tok[idx]
        g = torch.Generator().manual_seed(seed)  # CPU generator, same protocol shape
        tot, cnt = 0.0, 0
        for s in range(0, z1.shape[0], val_batch):
            b = z1[s:s + val_batch]
            n = b.shape[0]
            z0 = torch.randn(b.shape, generator=g)
            t = torch.rand(n, generator=g).clamp(1e-3, 1 - 1e-3)
            tt = t[:, None, None]
            zt = (1 - tt) * z0 + tt * b
            x = zt - tt * mu
            c = x @ V
            v = (c * gain(lam[None, None], tt)) @ V.t() + mu
            tot += float(((v - (b - z0)) ** 2).mean()) * n
            cnt += n
        return tot / max(cnt, 1)

    res = {
        "n_train": int(tr.numel()),
        "n_val": int(va.numel()),
        "v_zero_analytic": 2.0,
        "gauss_shared_cov_val": flow_loss(va),
        "gauss_shared_cov_train_subset": flow_loss(tr[:1500]),
        "dims": {"n_tokens": 64, "token_dim": 64},
        "note": "shared 64x64 covariance + mean over all token positions; analytic Gaussian flow loss; CPU generator so slightly different RNG stream from CUDA training val",
    }
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(res, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
