"""Decoder-only latency benchmark for C2 / patch AE checkpoints (no dataset needed).

Usage:
  python scripts/_c2_latency_bench.py --ckpt runs/c2_go_no_go/ckpt_c2_k256_d16/model_best.pt --type c2
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from dataclasses import asdict, fields, is_dataclass

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def clean(sd):
    return {k.replace("module.", ""): v for k, v in sd.items()}


def filter_cfg(cls, raw):
    if is_dataclass(cls):
        names = {f.name for f in fields(cls)}
        return {k: v for k, v in raw.items() if k in names}
    return raw


def build(ckpt, kind, device):
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    cfg_raw = dict(ck["cfg"])
    if kind == "c2":
        from pi.models.gaussian_tokenizer import GaussTokenConfig, GaussTokenizer
        model = GaussTokenizer(GaussTokenConfig(**filter_cfg(GaussTokenConfig, cfg_raw)))
    else:
        from pi.models.patch_ae_256 import PatchAE256, PatchAE256Config
        model = PatchAE256(PatchAE256Config(**filter_cfg(PatchAE256Config, cfg_raw)))
    model.load_state_dict(clean(ck["model"]))
    model.to(device).eval()
    return model, ck


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--type", choices=["c2", "patchae"], required=True)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    model, ck = build(args.ckpt, args.type, dev)
    if args.type == "c2":
        cfg = model.cfg
        mu = torch.rand(1, cfg.n_primitives, 2, device=dev) * 2 - 1
        sig = torch.full((1, cfg.n_primitives, 2), 0.05, device=dev)
        h = torch.randn(1, cfg.n_primitives, cfg.feat_dim, device=dev) * 0.1
        alpha = torch.ones(1, cfg.n_primitives, device=dev)
        prim = (mu, sig, h, alpha)
        fn = lambda: model.decode(prim)
    else:
        tokens = torch.randn(1, model.n_tokens, model.cfg.latent_ch, device=dev) * 0.1
        fn = lambda: model.decode(tokens)
    with torch.inference_mode():
        for _ in range(args.warmup):
            fn()
        if dev.type == "cuda":
            torch.cuda.synchronize()
        ts = []
        for _ in range(args.iters):
            if dev.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            fn()
            if dev.type == "cuda":
                torch.cuda.synchronize()
            ts.append((time.perf_counter() - t0) * 1000)
    arr = np.asarray(ts)
    out = {
        "ckpt": os.path.abspath(args.ckpt), "type": args.type,
        "device": str(dev), "gpu": torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu",
        "torch": torch.__version__, "cuda": torch.version.cuda, "platform": platform.platform(),
        "warmup": args.warmup, "iters": args.iters,
        "mean_ms": float(arr.mean()), "median_ms": float(np.median(arr)),
        "p95_ms": float(np.percentile(arr, 95)), "min_ms": float(arr.min()), "max_ms": float(arr.max()),
        "params_m": sum(p.numel() for p in model.parameters()) / 1e6,
        "cfg": asdict(model.cfg),
    }
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
