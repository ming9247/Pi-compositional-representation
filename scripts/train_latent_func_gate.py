"""方向二 PoC 训练/重建门：LatentFunc vs Patch-AE，同为 640 维 latent 预算。

用法（.venv python，有 CUDA）：
  & D:\\Pi\\.venv\\Scripts\\python.exe scripts\\train_latent_func_gate.py --kind func --steps 5000
  & D:\\Pi\\.venv\\Scripts\\python.exe scripts\\train_latent_func_gate.py --kind patch --steps 5000

产出 out/<kind>/{model.pt, metrics.json, recon_val.npy, orig_val.npy, val_idx.npy}
指标：潜空间 MSE / L1 / cosine / PSNR（在按 manifest 标准化的 latent 上算）。
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, r"D:\Pi")
from pi.models.latent_func import (  # noqa: E402
    LatentFuncConfig, LatentFuncTokenizer, PatchAECfg, PatchLatentAE, count_params,
)

LAT = r"D:\Pi\runs\real\qwen15k\latents.npy"
MAN = r"D:\Pi\runs\real\qwen15k\manifest.json"
DEFAULT_OUT = r"D:\Pi\runs\latent_func_gate"


def load_norm_latents(dev):
    m = json.load(open(MAN, encoding="utf-8"))
    L = np.load(LAT, mmap_mode="r")
    cmean = np.array(m["latent_channel_mean"], dtype=np.float32).reshape(1, 4, 1, 1)
    cstd = np.array(m["latent_channel_std"], dtype=np.float32).reshape(1, 4, 1, 1)
    z = (np.asarray(L, dtype=np.float32) - cmean) / cstd     # (N,4,32,32)
    return torch.from_numpy(z).to(dev), (cmean, cstd), m


def get_split(n, out):
    p = os.path.join(out, "split.npz")
    if os.path.exists(p):
        d = np.load(p)
        return d["train"], d["val"]
    rng = np.random.default_rng(12345)
    perm = rng.permutation(n)
    nval = max(16, int(n * 0.05))
    val = np.sort(perm[:nval])
    train = np.sort(perm[nval:])
    os.makedirs(out, exist_ok=True)
    np.savez(p, train=train, val=val)
    return train, val


def build(kind, args):
    if kind == "func":
        cfg = LatentFuncConfig(res=32, in_ch=4, width=args.width, depth=args.depth,
                               n_slots=args.n_slots, feat_dim=args.feat_dim,
                               coord_bands=args.coord_bands, max_freq=args.max_freq,
                               stem_div=args.stem_div, sigma_min=args.sigma_min,
                               sigma_max=args.sigma_max)
        return LatentFuncTokenizer(cfg)
    cfg = PatchAECfg(res=32, in_ch=4, width=48, latent_ch=10, grid=8)
    return PatchLatentAE(cfg)


@torch.no_grad()
def evaluate(model, zval, bs=128):
    model.eval()
    n = zval.shape[0]
    mse_s = 0.0
    l1_s = 0.0
    cos_s = 0.0
    for s in range(0, n, bs):
        zb = zval[s:s + bs]
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=zval.is_cuda):
            xhat, _ = model(zb)
        xhat = xhat.float()
        mse_s += F.mse_loss(xhat, zb, reduction="sum").item()
        l1_s += (xhat - zb).abs().sum().item()
        cos_s += F.cosine_similarity(xhat.flatten(1), zb.flatten(1), dim=1).sum().item()
    cnt = n * zval[0].numel()
    mse = mse_s / cnt
    l1 = l1_s / cnt
    cos = cos_s / n
    psnr = 10.0 * math.log10(1.0 / max(mse, 1e-12))
    model.train()
    return {"val_mse": mse, "val_l1": l1, "val_cosine": cos, "val_latent_psnr": psnr}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", required=True, choices=["func", "patch"])
    ap.add_argument("--steps", type=int, default=5000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--tag", default="", help="输出子目录名（默认=kind）")
    ap.add_argument("--n_slots", type=int, default=32)
    ap.add_argument("--feat_dim", type=int, default=16)
    ap.add_argument("--width", type=int, default=96)
    ap.add_argument("--depth", type=int, default=3)
    ap.add_argument("--coord_bands", type=int, default=8)
    ap.add_argument("--max_freq", type=float, default=8.0)
    ap.add_argument("--stem_div", type=int, default=4, choices=[2, 4])
    ap.add_argument("--sigma_min", type=float, default=0.05)
    ap.add_argument("--sigma_max", type=float, default=0.6)
    ap.add_argument("--log_every", type=int, default=250)
    ap.add_argument("--val_every", type=int, default=1000)
    ap.add_argument("--n_vis", type=int, default=16)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    outdir = os.path.join(args.out, args.tag or args.kind)
    os.makedirs(outdir, exist_ok=True)

    Z, (cmean, cstd), man = load_norm_latents(dev)
    N = Z.shape[0]
    tr_idx, va_idx = get_split(N, args.out)
    ztr = Z[torch.from_numpy(tr_idx).to(dev)]
    zva = Z[torch.from_numpy(va_idx).to(dev)]
    print(f"[data] N={N} train={len(tr_idx)} val={len(va_idx)} dev={dev} "
          f"ztr {tuple(ztr.shape)} mean={ztr.mean().item():.3f} std={ztr.std().item():.3f}", flush=True)

    model = build(args.kind, args).to(dev)
    nparam = count_params(model)
    print(f"[model] kind={args.kind} params={nparam/1e6:.3f}M n_tokens={model.n_tokens} "
          f"latent_ch={model.latent_ch} total={model.n_tokens*model.latent_ch}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01, fused=(dev.type == "cuda"))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(args.steps, 1))
    gen = torch.Generator(device=dev).manual_seed(args.seed + 777)
    ntr = ztr.shape[0]

    t0 = time.time()
    loss_acc = 0.0
    loss_n = 0
    val_hist = []
    model.train()
    for step in range(1, args.steps + 1):
        idx = torch.randint(0, ntr, (args.batch,), device=dev, generator=gen)
        zb = ztr[idx]
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
            xhat, _ = model(zb)
        xhat = xhat.float()
        loss = F.mse_loss(xhat, zb) + 0.5 * F.l1_loss(xhat, zb)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        loss_acc += float(loss.item())
        loss_n += 1
        if step % args.log_every == 0 or step == 1:
            el = time.time() - t0
            print(f"step {step:5d}/{args.steps} loss {loss_acc/loss_n:.5f} "
                  f"{el:.0f}s {step/el:.1f}it/s", flush=True)
            loss_acc = 0.0
            loss_n = 0
        if step % args.val_every == 0 or step == args.steps:
            ev = evaluate(model, zva)
            ev["step"] = step
            val_hist.append(ev)
            print(f"  VAL step {step} " + " ".join(f"{k}={v:.4f}" for k, v in ev.items() if k != "step"), flush=True)

    final = evaluate(model, zva)
    # 保存可视化用重建（前 n_vis 张）
    nv = min(args.n_vis, zva.shape[0])
    with torch.no_grad():
        xhat_vis, _ = model(zva[:nv])
    xhat_vis = xhat_vis.float().cpu().numpy()
    orig_vis = zva[:nv].float().cpu().numpy()
    np.save(os.path.join(outdir, "recon_val.npy"), xhat_vis)
    np.save(os.path.join(outdir, "orig_val.npy"), orig_vis)
    np.save(os.path.join(outdir, "val_idx.npy"), va_idx[:nv])

    metrics = {
        "kind": args.kind, "params": nparam, "n_tokens": model.n_tokens,
        "latent_ch": model.latent_ch, "total_latent": model.n_tokens * model.latent_ch,
        "steps": args.steps, "batch": args.batch, "lr": args.lr,
        "final": final, "val_history": val_hist,
        "manifest_recon_psnr_mean": man.get("recon_psnr_mean"),
    }
    json.dump(metrics, open(os.path.join(outdir, "metrics.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    torch.save({"model": model.state_dict(), "cfg": vars(model.cfg) if hasattr(model, "cfg") else {},
                "kind": args.kind, "stats": (cmean, cstd), "metrics": metrics},
               os.path.join(outdir, "model.pt"))
    print(f"\n[{args.kind}] FINAL " + " ".join(f"{k}={v:.4f}" for k, v in final.items()), flush=True)
    print(f"saved {outdir}/model.pt + metrics.json + recon_val.npy", flush=True)


if __name__ == "__main__":
    main()
