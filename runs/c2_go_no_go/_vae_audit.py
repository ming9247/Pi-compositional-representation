"""Frozen SD1.5 VAE (vae-ft-mse-840000) recon audit on the C2 256px cache (task-1).

Loads VAE via pi.models.vae_io.load_sd_vae (ComfyUI python required), does
encode->decode on:
  * split_v2 val indices[:64]  (main audit set)
  * manifest indices 0..7      (direct reproduction of manifest recon_psnr_mean)
Computes per-image PSNR with pred/target in [0,1], writes vae_audit_details.json.
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np
import torch

ROOT = r"D:\Pi"
sys.path.insert(0, ROOT)

from pi.models.vae_io import load_sd_vae  # noqa: E402

NPY = os.path.join(ROOT, "runs", "c2_go_no_go", "images_256.npy")
SPLIT = os.path.join(ROOT, "runs", "real", "qwen15k", "split_v2.json")
MANIFEST = os.path.join(ROOT, "runs", "real", "qwen15k", "manifest.json")
OUT = os.path.join(ROOT, "runs", "c2_go_no_go", "vae_audit_details.json")


@torch.no_grad()
def psnr_batch(vae, sf, arr: np.ndarray, idx: list[int], device: str, batch: int = 8) -> dict:
    per_image = []
    t0 = time.time()
    for s in range(0, len(idx), batch):
        ids = idx[s:s + batch]
        imgs = np.stack([np.asarray(arr[i], dtype=np.uint8) for i in ids], axis=0)  # (B,256,256,3)
        x01 = torch.from_numpy(imgs).permute(0, 3, 1, 2).float().to(device) / 255.0
        x = x01 * 2.0 - 1.0
        z = vae.encode(x).latent_dist.mode() * sf
        rec = vae.decode(z / sf).sample.clamp(-1, 1)
        pred01 = (rec + 1.0) / 2.0
        mse = torch.mean((pred01 - x01) ** 2, dim=(1, 2, 3))
        psnr = 10.0 * torch.log10(1.0 / mse)
        for j, i in enumerate(ids):
            per_image.append({"index": int(i), "psnr_db": float(psnr[j].item()),
                              "mse": float(mse[j].item())})
    vals = np.array([p["psnr_db"] for p in per_image], dtype=np.float64)
    mses = np.array([p["mse"] for p in per_image], dtype=np.float64)
    return {
        "indices": [int(i) for i in idx],
        "n": len(idx),
        "psnr_mean": float(vals.mean()),
        "psnr_median": float(np.median(vals)),
        "psnr_std": float(vals.std(ddof=1)) if len(vals) > 1 else 0.0,
        "psnr_min": float(vals.min()),
        "psnr_max": float(vals.max()),
        "psnr_p5": float(np.percentile(vals, 5)),
        "psnr_p95": float(np.percentile(vals, 95)),
        "psnr_pooled": float(10.0 * np.log10(1.0 / mses.mean())),
        "per_image": per_image,
        "elapsed_sec": round(time.time() - t0, 2),
    }


def main() -> None:
    man = json.load(open(MANIFEST, encoding="utf-8"))
    sp = json.load(open(SPLIT, encoding="utf-8"))
    arr = np.lib.format.open_memmap(NPY, mode="r")
    print(f"[vae-audit] npy {arr.shape} {arr.dtype}", flush=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    vae, sf = load_sd_vae(device)
    print(f"[vae-audit] VAE loaded on {device}, scaling_factor={sf}", flush=True)
    n_params = sum(p.numel() for p in vae.parameters())
    print(f"[vae-audit] params={n_params/1e6:.2f}M", flush=True)

    val_idx = [int(i) for i in sp["val"][:64]]
    val_res = psnr_batch(vae, sf, arr, val_idx, device)
    print(f"[vae-audit] val64 mean={val_res['psnr_mean']:.4f} median={val_res['psnr_median']:.4f} "
          f"std={val_res['psnr_std']:.4f}", flush=True)

    first8 = list(range(8))
    first8_res = psnr_batch(vae, sf, arr, first8, device)
    print(f"[vae-audit] first8 mean={first8_res['psnr_mean']:.4f} median={first8_res['psnr_median']:.4f}",
          flush=True)

    # manifest reproduction: prep_qwen_dataset.py computes one psnr scalar from the first
    # batch of 16 (len(recon_pairs_x) < 8 is checked before the batch), i.e. mean over first 16.
    first16 = list(range(16))
    first16_res = psnr_batch(vae, sf, arr, first16, device)
    print(f"[vae-audit] first16 mean={first16_res['psnr_mean']:.4f} median={first16_res['psnr_median']:.4f}",
          flush=True)

    manifest_psnr = float(man["recon_psnr_mean"])
    report = {
        "vae": {
            "path": os.environ.get("PI_VAE_PATH", r"D:\ComfyUI-aki-v1.4\ComfyUI-aki-v1.4\models\vae\vae-ft-mse-840000-ema-pruned.safetensors"),
            "scaling_factor": sf,
            "params_m": n_params / 1e6,
            "device": device,
            "torch": torch.__version__,
            "preprocess": "uint8 RGB cache /255 -> [0,1] -> *2-1 -> [-1,1]; encode mode()*sf; decode(z/sf).clamp(-1,1); PSNR in [0,1]",
        },
        "val_first64": val_res,
        "manifest_first8": first8_res,
        "manifest_first16": first16_res,
        "manifest_recon_psnr_mean": manifest_psnr,
        "val64_minus_manifest_db": val_res["psnr_mean"] - manifest_psnr,
        "first8_minus_manifest_db": first8_res["psnr_mean"] - manifest_psnr,
        "first16_minus_manifest_db": first16_res["psnr_mean"] - manifest_psnr,
    }
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"[vae-audit] wrote {OUT}", flush=True)
    print(json.dumps({k: report[k] for k in ("manifest_recon_psnr_mean", "val64_minus_manifest_db",
                                             "first8_minus_manifest_db", "first16_minus_manifest_db")},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
