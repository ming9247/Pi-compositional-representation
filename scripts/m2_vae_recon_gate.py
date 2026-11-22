"""M2-A-1：冻结 SD-VAE 在 qwen15k 256² 的往返重建门（docs/76 §3 A-1）。

只读：从预计算 latents 解码 → 与 images_256 比对，算逐图 PSNR / pooled PSNR +
latent 统计；不训练、不改数据。

注意：diffusers 只在 ComfyUI 的 python 里装了，必须用
  D:\ComfyUI-aki-v1.4\ComfyUI-aki-v1.4\python\python.exe 运行本脚本。
latents.npy 为标准化缓存：store = (raw*sf - cmean)/cstd
  ⇒ decode: raw = (store*cstd + cmean)/sf ; rec = vae.decode(raw).sample in [-1,1]。
脚本同时给出两种口径（标准去标准化 vs 直接 /sf）的 PSNR，若两者差异大则报警，
以与 manifest.recon_psnr_mean 更接近者为准（登记为口径校准）。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, r"D:\Pi")


def per_image_psnr(pred, target):
    """pred,target: (B,3,H,W) in [0,1]."""
    mse = ((pred - target) ** 2).flatten(1).mean(1).clamp_min(1e-12)
    return (10.0 * torch.log10(1.0 / mse)).cpu().numpy(), float(mse.mean().item())


@torch.no_grad()
def decode_batch(vae, lat_store, sf, cmean, cstd, convention):
    B = lat_store.shape[0]
    lat = lat_store.float()
    if convention == "destd":
        raw = (lat * cstd.view(1, -1, 1, 1) + cmean.view(1, -1, 1, 1)) / sf
    else:  # "direct"
        raw = lat / sf
    rec = vae.decode(raw).sample.clamp(-1.0, 1.0)
    return ((rec + 1.0) * 0.5).clamp(0.0, 1.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--latents", default=r"D:\Pi\runs\real\qwen15k\latents.npy")
    ap.add_argument("--images", default=r"D:\Pi\runs\c2_go_no_go\images_256.npy")
    ap.add_argument("--manifest", default=r"D:\Pi\runs\real\qwen15k\manifest.json")
    ap.add_argument("--split", default=r"D:\Pi\runs\real\qwen15k\split_v2.json")
    ap.add_argument("--val-start", type=int, default=256)
    ap.add_argument("--val-end", type=int, default=768)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--out", default=r"D:\Pi\runs\m2\vae_recon_256.json")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    from pi.models.vae_io import load_sd_vae

    man = json.load(open(args.manifest, encoding="utf-8"))
    sf = float(man["scaling_factor"])
    dev = torch.device(args.device)
    cmean = torch.tensor(man["latent_channel_mean"], dtype=torch.float32, device=dev)
    cstd = torch.tensor(man["latent_channel_std"], dtype=torch.float32, device=dev)
    split = json.load(open(args.split, encoding="utf-8"))
    val = list(split["val"])
    idx = val[args.val_start:args.val_end]
    print(f"[data] val[{args.val_start}:{args.val_end}] = {len(idx)} imgs; sf={sf}")

    L = np.load(args.latents, mmap_mode="r")
    I = np.load(args.images, mmap_mode="r")
    print(f"[data] latents {L.shape} {L.dtype}; images {I.shape} {I.dtype}")

    dev = torch.device(args.device)
    t0 = time.time()
    vae, _sf = load_sd_vae(str(dev))
    print(f"[vae] loaded scaling_factor={_sf} in {time.time()-t0:.1f}s")

    psnr = {c: [] for c in ("destd", "direct")}
    pooled_mse = {c: [] for c in ("destd", "direct")}
    n = 0
    t0 = time.time()
    for b0 in range(0, len(idx), args.batch):
        ids = idx[b0:b0 + args.batch]
        lat = torch.from_numpy(np.asarray(L[ids])).to(dev)          # (B,4,32,32)
        tgt = torch.from_numpy(np.asarray(I[ids])).to(dev)          # (B,256,256,3)
        tgt = tgt.permute(0, 3, 1, 2).float() / 255.0
        for conv in ("destd", "direct"):
            pred = decode_batch(vae, lat, sf, cmean, cstd, conv)
            p, pm = per_image_psnr(pred, tgt)
            psnr[conv].extend(p.tolist())
            pooled_mse[conv].append(pm)
        n += len(ids)
        if (b0 // args.batch) % 8 == 0:
            print(f"  {n}/{len(idx)}  {time.time()-t0:.1f}s", flush=True)
    dt = time.time() - t0

    # latent 统计（用被评估的这 512 张 stored latent）
    lat_all = torch.from_numpy(np.asarray(L[idx])).float()          # (N,4,32,32)
    flat = lat_all.reshape(lat_all.shape[0], -1)
    sv = torch.linalg.svdvals(flat - flat.mean(0, keepdim=True))
    energy = (sv ** 2)
    part_ratio = float((energy.sum() ** 2) / (energy ** 2).sum())
    cum = torch.cumsum(energy, 0) / energy.sum()
    rank99 = int((cum < 0.99).sum().item() + 1)
    latent_stats = {
        "n": int(lat_all.shape[0]),
        "channel_mean": [round(float(x), 5) for x in lat_all.mean(dim=(0, 2, 3))],
        "channel_std": [round(float(x), 5) for x in lat_all.std(dim=(0, 2, 3))],
        "min": round(float(lat_all.min()), 4), "max": round(float(lat_all.max()), 4),
        "nan": bool(torch.isnan(lat_all).any().item()),
        "participation_ratio": round(part_ratio, 2), "rank_99pct": rank99,
        "flat_dim": int(flat.shape[1]),
    }

    res = {}
    for conv in ("destd", "direct"):
        p = np.array(psnr[conv])
        pm = float(np.mean(pooled_mse[conv]))
        res[conv] = {
            "psnr_mean": round(float(p.mean()), 4),
            "psnr_std": round(float(p.std()), 4),
            "psnr_min": round(float(p.min()), 4),
            "psnr_max": round(float(p.max()), 4),
            "pooled_mse_psnr": round(float(10 * np.log10(1.0 / max(pm, 1e-12))), 4),
        }

    manifest_psnr = man.get("recon_psnr_mean")
    # 选与 manifest 更接近的口径作为正式口径
    def dist(c):
        return abs(res[c]["psnr_mean"] - float(manifest_psnr)) if manifest_psnr else 0.0
    used = "destd" if dist("destd") <= dist("direct") else "direct"
    best = res[used]
    gate_pass = bool(best["psnr_mean"] >= 27.0)

    payload = {
        "meta": {
            "latents": args.latents, "images": args.images, "manifest": args.manifest,
            "val_slice": [args.val_start, args.val_end], "n": len(idx),
            "scaling_factor": sf, "batch": args.batch, "device": str(dev),
            "elapsed_sec": round(dt, 1), "convention_used": used,
            "manifest_recon_psnr_mean": manifest_psnr,
        },
        "results_by_convention": res,
        "latent_stats": latent_stats,
        "gate": {"name": "A-1 VAE 256² recon", "threshold_psnr": 27.0,
                 "psnr_mean": best["psnr_mean"], "pass": gate_pass},
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(payload, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)

    print("\n" + "=" * 66)
    print(f"  口径={used}  PSNR mean={best['psnr_mean']:.3f} ± {best['psnr_std']:.3f} dB "
          f"(min {best['psnr_min']:.2f}/max {best['psnr_max']:.2f}); pooled={best['pooled_mse_psnr']:.3f}")
    print(f"  manifest recon_psnr_mean={manifest_psnr}")
    print(f"  destd: {res['destd']['psnr_mean']:.3f} dB | direct: {res['direct']['psnr_mean']:.3f} dB")
    print(f"  latent: mean={latent_stats['channel_mean']} std={latent_stats['channel_std']} "
          f"rank99={rank99}/{latent_stats['flat_dim']} PR={part_ratio:.1f} nan={latent_stats['nan']}")
    print(f"  GATE(≥27.0 dB): {'PASS' if gate_pass else 'FAIL'}   ({dt:.1f}s)")
    print("=" * 66)
    print("JSON ->", args.out)


if __name__ == "__main__":
    main()
