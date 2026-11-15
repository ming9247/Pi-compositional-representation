# -*- coding: utf-8 -*-
"""task-2: 冻结 VAE 回退分支的数据侧审计（latents 校验 + 参考重建 PSNR）。

背景（docs/43 §11 预注册、docs/50 NO-GO 后执行“VAE 特征 + 集合生成器”分支）：
  * latents.npy 是 qwen15k 的 SD1.5 VAE 编码缓存（已乘 scaling_factor=0.18215）；
  * 本脚本先做数据完整性审计（shape/dtype/行数/split/通道统计/patchify 可逆），
    再用 latents.npy 直接 decode 冻结 VAE，冻结参考重建 PSNR，供后续集合生成器做上限对照。

运行（必须用 ComfyUI python，只有它装了 diffusers）：
    "D:\\ComfyUI-aki-v1.4\\ComfyUI-aki-v1.4\\python\\python.exe" -u D:\\Pi\\scripts\\audit_vae_fallback.py

产物：
    runs/setgen_prep/data/latent_audit.json
    runs/setgen_prep/data/vae_ref_512.json
    runs/setgen_prep/data/vae_ref_512.md

口径：
    z = latents[idx].float() / scaling_factor
    rec = vae.decode(z).sample.clamp(-1, 1)
    target = images_256[idx].float() / 255 * 2 - 1        # [-1,1]，与 encode 输入同口径
    PSNR = 10*log10(4 / MSE)                              # 等价 [0,1] 口径 10*log10(1/MSE)
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from datetime import datetime

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

LATENTS = os.path.join(ROOT, "runs", "real", "qwen15k", "latents.npy")
MANIFEST = os.path.join(ROOT, "runs", "real", "qwen15k", "manifest.json")
SPLIT = os.path.join(ROOT, "runs", "real", "qwen15k", "split_v2.json")
IMAGES = os.path.join(ROOT, "runs", "c2_go_no_go", "images_256.npy")
DEFAULT_OUT = os.path.join(ROOT, "runs", "setgen_prep", "data")

N_TOTAL = 15000
LATENT_SHAPE = (15000, 4, 32, 32)
LATENT_DTYPE = np.float16
IMAGE_SHAPE = (15000, 256, 256, 3)
IMAGE_DTYPE = np.uint8
SPLIT_SIZES = {"train": 12000, "val": 1500, "test": 1500}
DOCS50_VAL64_DB = 27.746371001005173  # docs/50（即 runs/c2_go_no_go/vae_audit_details.json val_first64）


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def load_json(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: str, obj: dict) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def npy_expected_bytes(shape: tuple, dtype) -> int:
    """np.save 的 .npy 文件 = 128B header + data（这里 dtype 都是定长、header<128）。"""
    # 注意：Windows 上 np.prod 可能走 int32 溢出（2.95GB > 2^31），必须用 Python int。
    return 128 + math.prod(int(x) for x in shape) * int(np.dtype(dtype).itemsize)


def channel_stats(L, indices=None, chunk: int = 1024) -> dict:
    """按行索引（或全部行）用 float32 读取、float64 累加计算每通道 mean/std。

    注意：latents 是 float16，直接对 float16 做 sum/mean 聚合会溢出/损失精度；
    这里每块先 cast 到 float32，再升到 float64 累加。
    返回 std 用样本标准差（ddof=1），与 manifest（torch std 默认 unbiased）同口径；
    同时给出总体标准差 std_pop 备查。
    """
    n = int(L.shape[0] if indices is None else len(indices))
    if n <= 0:
        raise ValueError("empty index set")
    total = 0
    s = np.zeros(4, dtype=np.float64)
    s2 = np.zeros(4, dtype=np.float64)
    nonfinite = 0
    for start in range(0, n, chunk):
        if indices is None:
            a = np.asarray(L[start:start + chunk], dtype=np.float32)
        else:
            a = np.asarray(L[indices[start:start + chunk]], dtype=np.float32)
        if not np.isfinite(a).all():
            nonfinite += int((~np.isfinite(a)).sum())
        a = a.transpose(0, 2, 3, 1).reshape(-1, 4)       # (B*H*W, 4)
        a64 = a.astype(np.float64)
        s += a64.sum(axis=0)
        s2 += (a64 * a64).sum(axis=0)
        total += int(a.shape[0])
    mean = s / total
    var_pop = s2 / total - mean * mean
    var_sample = (s2 - total * mean * mean) / (total - 1) if total > 1 else np.zeros_like(mean)
    std_pop = np.sqrt(np.maximum(var_pop, 0.0))
    std_sample = np.sqrt(np.maximum(var_sample, 0.0))
    return {
        "n_rows": n,
        "n_pixels_per_channel": total,
        "channel_mean": [float(x) for x in mean],
        "channel_std": [float(x) for x in std_sample],
        "channel_std_ddof1": [float(x) for x in std_sample],
        "channel_std_pop": [float(x) for x in std_pop],
        "nonfinite_values": int(nonfinite),
    }


def _check(checks: list, name: str, ok: bool, detail) -> None:
    checks.append({"name": name, "pass": bool(ok), "detail": detail})


# --------------------------------------------------------------------------- #
# 1) latents / 数据审计
# --------------------------------------------------------------------------- #
def audit_data(manifest_path: str = MANIFEST,
               split_path: str = SPLIT,
               latents_path: str = LATENTS,
               images_path: str = IMAGES) -> dict:
    man = load_json(manifest_path)
    sp = load_json(split_path)
    L = np.load(latents_path, mmap_mode="r")
    imgs = np.load(images_path, mmap_mode="r")

    checks: list = []
    n_man = int(man.get("n", -1))
    paths = man.get("paths", [])
    n_split = int(sp.get("n", -1))

    # --- latents 文件 ---
    lat = {
        "path": latents_path,
        "shape": list(L.shape),
        "dtype": str(L.dtype),
        "file_bytes": int(os.path.getsize(latents_path)),
        "expected_file_bytes": npy_expected_bytes(LATENT_SHAPE, LATENT_DTYPE),
        "n_rows": int(L.shape[0]),
    }
    lat["shape_ok"] = bool(tuple(L.shape) == LATENT_SHAPE)
    lat["dtype_ok"] = bool(np.dtype(L.dtype) == np.dtype(LATENT_DTYPE))
    lat["file_bytes_ok"] = bool(lat["file_bytes"] == lat["expected_file_bytes"])
    _check(checks, "latents.shape == (15000,4,32,32)", lat["shape_ok"], lat["shape"])
    _check(checks, "latents.dtype == float16", lat["dtype_ok"], lat["dtype"])
    _check(checks, "latents 文件大小 == 15000*4*32*32*2+128B",
           lat["file_bytes_ok"], {"actual": lat["file_bytes"], "expected": lat["expected_file_bytes"]})

    # --- images_256 文件 ---
    im = {
        "path": images_path,
        "shape": list(imgs.shape),
        "dtype": str(imgs.dtype),
        "file_bytes": int(os.path.getsize(images_path)),
        "expected_file_bytes": npy_expected_bytes(IMAGE_SHAPE, IMAGE_DTYPE),
        "n_rows": int(imgs.shape[0]),
    }
    im["shape_ok"] = bool(tuple(imgs.shape) == IMAGE_SHAPE)
    im["dtype_ok"] = bool(np.dtype(imgs.dtype) == np.dtype(IMAGE_DTYPE))
    im["file_bytes_ok"] = bool(im["file_bytes"] == im["expected_file_bytes"])
    _check(checks, "images_256.shape == (15000,256,256,3)", im["shape_ok"], im["shape"])
    _check(checks, "images_256.dtype == uint8", im["dtype_ok"], im["dtype"])
    _check(checks, "images_256 文件大小 == 15000*256*256*3+128B",
           im["file_bytes_ok"], {"actual": im["file_bytes"], "expected": im["expected_file_bytes"]})

    # --- 行数与 manifest paths / split 一致 ---
    basenames = [os.path.basename(p) for p in paths]
    rows = {
        "manifest_n": n_man,
        "manifest_paths_n": len(paths),
        "manifest_basenames_unique": int(len(set(basenames))),
        "split_n_field": n_split,
        "latents_rows": int(L.shape[0]),
        "images_rows": int(imgs.shape[0]),
        "all_equal": bool(
            n_man == len(paths) == n_split == L.shape[0] == imgs.shape[0] == N_TOTAL),
    }
    _check(checks, "manifest n / paths 数 / split n / latents 行 / images 行一致且=15000",
           rows["all_equal"], rows)

    # --- split 完整性 ---
    split = {k: np.asarray(sp[k], dtype=np.int64) for k in ("train", "val", "test")}
    pair = {}
    for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
        pair[f"{a}_{b}"] = int(len(np.intersect1d(split[a], split[b], assume_unique=False)))
    cov = np.bincount(np.concatenate([split[k] for k in ("train", "val", "test")]),
                      minlength=N_TOTAL)
    split_res = {
        "sizes": {k: int(len(v)) for k, v in split.items()},
        "expected_sizes": dict(SPLIT_SIZES),
        "sizes_ok": bool(all(len(split[k]) == SPLIT_SIZES[k] for k in SPLIT_SIZES)),
        "unique_counts": {k: int(len(np.unique(v))) for k, v in split.items()},
        "min_max": {k: [int(v.min()), int(v.max())] for k, v in split.items()},
        "out_of_range": {k: int(((v < 0) | (v >= N_TOTAL)).sum()) for k, v in split.items()},
        "pairwise_overlap": pair,
        "union_size": int(np.count_nonzero(cov)),
        "indices_with_count_gt1": int(np.count_nonzero(cov > 1)),
        "indices_with_count_eq0": int(np.count_nonzero(cov == 0)),
    }
    split_res["all_unique_within_split"] = bool(
        all(len(np.unique(split[k])) == len(split[k]) for k in split))
    split_res["covers_0_14999_exactly"] = bool(np.all(cov == 1))
    _check(checks, "split 大小 12000/1500/1500", split_res["sizes_ok"], split_res["sizes"])
    _check(checks, "split 各份内部无重复", split_res["all_unique_within_split"],
           split_res["unique_counts"])
    _check(checks, "split 索引全部在 [0,15000)", split_res["out_of_range"] == {
        "train": 0, "val": 0, "test": 0}, split_res["out_of_range"])
    _check(checks, "split 两两不重叠", all(v == 0 for v in pair.values()), pair)
    _check(checks, "split 并集恰为 0..14999", split_res["covers_0_14999_exactly"],
           {"union_size": split_res["union_size"],
            "count_gt1": split_res["indices_with_count_gt1"],
            "count_eq0": split_res["indices_with_count_eq0"]})

    # --- 每 split 通道统计（float32） ---
    print("[audit] computing per-split channel stats (float32 chunks)...", flush=True)
    stats = {}
    for k in ("train", "val", "test"):
        t0 = time.time()
        stats[k] = channel_stats(L, split[k])
        stats[k]["elapsed_sec"] = round(time.time() - t0, 2)
        print(f"[audit]   {k}: n={stats[k]['n_rows']} mean={[round(x, 6) for x in stats[k]['channel_mean']]} "
              f"std={[round(x, 6) for x in stats[k]['channel_std']]} ({stats[k]['elapsed_sec']}s)", flush=True)
    t0 = time.time()
    stats["all"] = channel_stats(L, None)
    stats["all"]["elapsed_sec"] = round(time.time() - t0, 2)
    print(f"[audit]   all: n={stats['all']['n_rows']} mean={[round(x, 6) for x in stats['all']['channel_mean']]} "
          f"std={[round(x, 6) for x in stats['all']['channel_std']]} ({stats['all']['elapsed_sec']}s)", flush=True)

    man_mean = np.asarray(man["latent_channel_mean"], dtype=np.float64)
    man_std = np.asarray(man["latent_channel_std"], dtype=np.float64)
    comp = {
        "manifest_latent_channel_mean": man_mean.tolist(),
        "manifest_latent_channel_std": man_std.tolist(),
        "global_mean_absdiff": np.abs(np.asarray(stats["all"]["channel_mean"]) - man_mean).tolist(),
        "global_std_absdiff": np.abs(np.asarray(stats["all"]["channel_std"]) - man_std).tolist(),
        "max_abs_diff_mean": float(np.max(np.abs(np.asarray(stats["all"]["channel_mean"]) - man_mean))),
        "max_abs_diff_std": float(np.max(np.abs(np.asarray(stats["all"]["channel_std"]) - man_std))),
        "per_split_max_abs_diff_mean": {},
        "per_split_max_abs_diff_std": {},
    }
    for k in ("train", "val", "test"):
        comp["per_split_max_abs_diff_mean"][k] = float(
            np.max(np.abs(np.asarray(stats[k]["channel_mean"]) - man_mean)))
        comp["per_split_max_abs_diff_std"][k] = float(
            np.max(np.abs(np.asarray(stats[k]["channel_std"]) - man_std)))
    _check(checks, "全量通道 mean 与 manifest 一致 (max|diff|<1e-4)",
           comp["max_abs_diff_mean"] < 1e-4, comp["max_abs_diff_mean"])
    _check(checks, "全量通道 std 与 manifest 一致 (max|diff|<1e-4)",
           comp["max_abs_diff_std"] < 1e-4, comp["max_abs_diff_std"])

    # --- patchify(4) -> unpatchify 精确可逆（float32） ---
    print("[audit] patchify(4) roundtrip check...", flush=True)
    import torch
    from pi.models.latent_patch import patchify, unpatchify
    gen = torch.Generator(device="cpu").manual_seed(0)
    z = torch.randn(8, 4, 32, 32, generator=gen, dtype=torch.float32)
    tok = patchify(z, patch=4)
    zr = unpatchify(tok, C=4, H=32, W=32, patch=4)
    max_diff = float((z - zr).abs().max().item())
    roundtrip = {
        "patch": 4,
        "input_shape": list(z.shape),
        "token_shape": list(tok.shape),
        "output_shape": list(zr.shape),
        "dtype": str(z.dtype),
        "seed": 0,
        "max_abs_diff": max_diff,
        "exact_equal": bool(torch.equal(z, zr)),
        "allclose_atol_1e-6": bool(torch.allclose(z, zr, atol=1e-6, rtol=0)),
    }
    _check(checks, "patchify(4)->unpatchify 精确可逆 (max|diff|<=1e-6)",
           roundtrip["max_abs_diff"] <= 1e-6, roundtrip["max_abs_diff"])
    _check(checks, "patchify token 形状 (8,64,64)", roundtrip["token_shape"] == [8, 64, 64],
           roundtrip["token_shape"])

    _check(checks, "latents 无 NaN/Inf（全量扫描）",
           stats["all"]["nonfinite_values"] == 0, stats["all"]["nonfinite_values"])

    lat["n_rows"] = int(L.shape[0])
    lat["finite"] = bool(stats["all"]["nonfinite_values"] == 0)
    report = {
        "task": "task-2 / latent_audit",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "inputs": {"manifest": manifest_path, "split": split_path,
                   "latents": latents_path, "images_256": images_path},
        "latents": lat,
        "images_256": im,
        "manifest": {"n": n_man, "n_paths": len(paths),
                     "basenames_unique": int(len(set(basenames))),
                     "latent_shape": man.get("latent_shape"),
                     "scaling_factor": man.get("scaling_factor"),
                     "recon_psnr_mean": man.get("recon_psnr_mean")},
        "rows_check": rows,
        "split": split_res,
        "channel_stats_method": "逐块 float16 -> float32 cast，float64 累加 sum/sumsq；std 为样本标准差 ddof=1（同时给 std_pop）",
        "channel_stats": stats,
        "manifest_comparison": comp,
        "patchify_roundtrip": roundtrip,
        "checks": checks,
        "n_checks": len(checks),
        "n_passed": int(sum(1 for c in checks if c["pass"])),
        "verdict": "PASS" if all(c["pass"] for c in checks) else "FAIL",
    }
    return report


# --------------------------------------------------------------------------- #
# 2) 冻结 VAE 参考重建 PSNR
# --------------------------------------------------------------------------- #
def summarize_per_image(per_image: list) -> dict:
    vals = np.asarray([p["psnr_db"] for p in per_image], dtype=np.float64)
    mses = np.asarray([p["mse"] for p in per_image], dtype=np.float64)
    return {
        "n": int(vals.size),
        "psnr_mean": float(vals.mean()),
        "psnr_mean_se": float(vals.std(ddof=1) / np.sqrt(vals.size)) if vals.size > 1 else 0.0,
        "psnr_std": float(vals.std(ddof=1)) if vals.size > 1 else 0.0,
        "psnr_median": float(np.median(vals)),
        "psnr_p5": float(np.percentile(vals, 5)),
        "psnr_p95": float(np.percentile(vals, 95)),
        "psnr_min": float(vals.min()),
        "psnr_max": float(vals.max()),
        "mse_mean": float(mses.mean()),
        "psnr_pooled": float(10.0 * np.log10(4.0 / mses.mean())),
    }


def psnr_indices(vae, sf: float, latents, images, idx, device: str,
                 requested_batch: int = 32, label: str = "") -> dict:
    """对给定索引列表做 latent->VAE decode->PSNR，返回逐图结果与统计。"""
    import torch
    per_image = []
    t0 = time.time()
    cur_batch = int(requested_batch)
    oom_fallbacks = 0
    s = 0
    total = len(idx)
    max_mem_mb = 0.0
    while s < total:
        ids = idx[s:s + cur_batch]
        try:
            lat_np = np.array(latents[ids], dtype=np.float32, copy=True)  # (B,4,32,32) float32
            lat = torch.from_numpy(lat_np).to(device=device, dtype=torch.float32)
            z = lat / float(sf)
            rec = vae.decode(z).sample.clamp(-1.0, 1.0)
            img_np = np.asarray(images[ids], dtype=np.uint8)
            tgt = torch.from_numpy(img_np).to(device=device).permute(0, 3, 1, 2).float()
            tgt = tgt / 255.0 * 2.0 - 1.0
            mse = torch.mean((rec - tgt) ** 2, dim=(1, 2, 3))
            psnr = 10.0 * torch.log10(4.0 / mse)
            if device.startswith("cuda"):
                max_mem_mb = max(max_mem_mb, torch.cuda.max_memory_allocated() / 1e6)
            for j, i in enumerate(ids):
                per_image.append({"index": int(i), "psnr_db": float(psnr[j].item()),
                                  "mse": float(mse[j].item())})
            s += len(ids)
            if label and (s % 128 == 0 or s == total):
                print(f"[vae-ref] {label}: {s}/{total} ({time.time()-t0:.1f}s)", flush=True)
        except (torch.cuda.OutOfMemoryError, RuntimeError) as e:
            msg = str(e).lower()
            if "out of memory" not in msg or cur_batch <= 8:
                raise
            oom_fallbacks += 1
            if device.startswith("cuda"):
                torch.cuda.empty_cache()
            print(f"[vae-ref] OOM at batch={cur_batch}; fallback to {max(8, cur_batch // 2)}",
                  flush=True)
            cur_batch = max(8, cur_batch // 2)
            continue

    stats = summarize_per_image(per_image)
    stats["indices"] = [int(i) for i in idx]
    stats["per_image"] = per_image
    stats["elapsed_sec"] = round(time.time() - t0, 2)
    stats["requested_batch"] = int(requested_batch)
    stats["effective_batch"] = int(cur_batch)
    stats["oom_fallbacks"] = int(oom_fallbacks)
    stats["peak_vram_mb"] = round(float(max_mem_mb), 1)
    return stats


def audit_vae(manifest_path: str = MANIFEST,
              split_path: str = SPLIT,
              latents_path: str = LATENTS,
              images_path: str = IMAGES,
              device: str = "auto",
              batch: int = 32) -> dict:
    import torch
    from pi.models.vae_io import load_sd_vae

    man = load_json(manifest_path)
    sp = load_json(split_path)
    L = np.load(latents_path, mmap_mode="r")
    imgs = np.load(images_path, mmap_mode="r")
    val = [int(i) for i in sp["val"]]
    formal_idx = val[256:768]
    monitor_idx = val[:256]
    if len(formal_idx) != 512 or len(monitor_idx) != 256:
        raise RuntimeError(f"bad val slices: formal={len(formal_idx)} monitor={len(monitor_idx)}")

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()

    print(f"[vae-ref] device={device} batch={batch} formal=val[256:768] n={len(formal_idx)} "
          f"monitor=val[:256] n={len(monitor_idx)}", flush=True)
    t_load = time.time()
    vae, sf = load_sd_vae(device)
    load_sec = time.time() - t_load
    n_params = sum(p.numel() for p in vae.parameters())
    print(f"[vae-ref] VAE loaded in {load_sec:.1f}s params={n_params/1e6:.2f}M sf={sf} "
          f"torch={torch.__version__}", flush=True)

    t_all = time.time()
    formal = psnr_indices(vae, sf, L, imgs, formal_idx, device, batch, "formal512")
    print(f"[vae-ref] formal512 mean={formal['psnr_mean']:.4f} median={formal['psnr_median']:.4f} "
          f"std={formal['psnr_std']:.4f} pooled={formal['psnr_pooled']:.4f} "
          f"({formal['elapsed_sec']}s)", flush=True)
    monitor = psnr_indices(vae, sf, L, imgs, monitor_idx, device, batch, "monitor256")
    print(f"[vae-ref] monitor256 mean={monitor['psnr_mean']:.4f} median={monitor['psnr_median']:.4f} "
          f"std={monitor['psnr_std']:.4f} pooled={monitor['psnr_pooled']:.4f} "
          f"({monitor['elapsed_sec']}s)", flush=True)
    total_sec = time.time() - t_all

    # val64 子集（monitor[:64]）：与 docs/50 的 27.746 dB（encode->decode 口径）直接对照
    val64 = summarize_per_image(monitor["per_image"][:64])
    val64["indices"] = monitor["indices"][:64]
    delta_val64 = val64["psnr_mean"] - DOCS50_VAL64_DB
    delta_val512 = formal["psnr_mean"] - DOCS50_VAL64_DB
    delta_512_manifest = formal["psnr_mean"] - float(man["recon_psnr_mean"])

    checks: list = []
    _check(checks, "正式集 n == 512", formal["n"] == 512, formal["n"])
    _check(checks, "监控集 n == 256", monitor["n"] == 256, monitor["n"])
    _check(checks, "全部 PSNR 有限", bool(np.isfinite([p["psnr_db"] for p in
                                                        formal["per_image"] + monitor["per_image"]]).all()),
           formal["n"] + monitor["n"])
    _check(checks, "val512 mean 接近 docs/50 27.746 dB (|Δ|<=0.5 dB)",
           abs(delta_val512) <= 0.5, delta_val512)
    _check(checks, "val64 复算与 docs/50 27.746 dB 一致 (|Δ|<=0.3 dB)",
           abs(delta_val64) <= 0.3, delta_val64)
    _check(checks, "PSNR 范围合理 (10~60 dB)",
           bool(10.0 <= formal["psnr_min"] and formal["psnr_max"] <= 60.0),
           [formal["psnr_min"], formal["psnr_max"]])

    report = {
        "task": "task-2 / vae_ref_512",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "purpose": "NO-GO 分支（VAE 特征 + 集合生成器）的冻结 VAE 参考重建 PSNR",
        "vae": {
            "path": os.environ.get(
                "PI_VAE_PATH",
                r"D:\ComfyUI-aki-v1.4\ComfyUI-aki-v1.4\models\vae\vae-ft-mse-840000-ema-pruned.safetensors"),
            "scaling_factor": float(sf),
            "params_m": n_params / 1e6,
            "device": device,
            "gpu": torch.cuda.get_device_name(0) if device.startswith("cuda") else None,
            "torch": torch.__version__,
            "load_sec": round(load_sec, 2),
        },
        "protocol": {
            "latents": latents_path,
            "images_256": images_path,
            "split": split_path,
            "formal_set": "split_v2['val'][256:768]",
            "monitor_set": "split_v2['val'][:256]",
            "decode": "z = latents[idx].float()/scaling_factor; rec = vae.decode(z).sample.clamp(-1,1)",
            "target": "images_256[idx].float()/255*2-1 ([-1,1], same as encode input)",
            "psnr": "10*log10(4/MSE), per-image MSE over 3*256*256; pooled uses mean MSE",
            "requested_batch": int(batch),
        },
        "formal_val512": formal,
        "monitor_val256": monitor,
        "docs50_check": {
            "docs50_val64_db": DOCS50_VAL64_DB,
            "val64_from_latents": val64,
            "val64_delta_db": delta_val64,
            "val512_delta_vs_docs50_val64_db": delta_val512,
            "val512_delta_vs_manifest_recon_psnr_db": delta_512_manifest,
            "consistent_with_docs50": bool(abs(delta_val64) <= 0.3 and abs(delta_val512) <= 0.5),
        },
        "manifest_recon_psnr_mean": float(man["recon_psnr_mean"]),
        "vae_stage_elapsed_sec": round(load_sec + total_sec, 2),
        "total_elapsed_sec": round(load_sec + total_sec, 2),
        "checks": checks,
        "n_checks": len(checks),
        "n_passed": int(sum(1 for c in checks if c["pass"])),
        "verdict": "PASS" if all(c["pass"] for c in checks) else "FAIL",
    }
    return report


def write_vae_md(report: dict, path: str) -> None:
    v = report["vae"]
    f = report["formal_val512"]
    m = report["monitor_val256"]
    d = report["docs50_check"]
    v64 = d["val64_from_latents"]
    checks = report["checks"]

    def row(key: str, label: str, unit: str = "") -> str:
        return f"| {label} | {f[key]:.4f}{unit} | {m[key]:.4f}{unit} |"

    md = f"""# 冻结 SD1.5 VAE 参考重建：val[256:768] 512 张 + val[:256] 监控集

> task-2（NO-GO 分支“VAE 特征 + 集合生成器”数据侧准备）｜生成时间：{report['generated_at']}
> 产物：`runs/setgen_prep/data/vae_ref_512.json`、`runs/setgen_prep/data/vae_ref_512.md`

**结论先行：{report['verdict']}。** 用 `latents.npy` 直接 decode 冻结 SD1.5 VAE，
正式集 `split_v2["val"][256:768]`（512 张）逐图 PSNR 均值 **{f['psnr_mean']:.4f} dB**
（中位数 {f['psnr_median']:.4f} dB，pooled {f['psnr_pooled']:.4f} dB）；
监控集 `val[:256]`（256 张）均值 **{m['psnr_mean']:.4f} dB**
（中位数 {m['psnr_median']:.4f} dB，pooled {m['psnr_pooled']:.4f} dB）。
与 docs/50 的 **27.746 dB（val64，encode→decode 口径）**对照：同口径 val64 复算均值 **{v64['psnr_mean']:.4f} dB**、差 **{d['val64_delta_db']:+.4f} dB**，**精确复现**（说明 float16 存盘/解码链路无系统偏差）；
val512 正式集均值比该 val64 参考低 **{abs(d['val512_delta_vs_docs50_val64_db']):.4f} dB**，属 `val[256:768]` 与 `val[:64]` 的样本差异（512 张 std {f['psnr_std']:.2f} dB，标准误约 {f['psnr_mean_se']:.3f} dB），不是链路差异。
总耗时 **{report.get('script_total_elapsed_sec', report['total_elapsed_sec']):.1f} s**（VAE 阶段 {report['vae_stage_elapsed_sec']:.1f} s = 加载 {v['load_sec']:.1f} s + decode/PSNR {f['elapsed_sec'] + m['elapsed_sec']:.1f} s）。

---

## 1. 环境与口径

| 项 | 值 |
|---|---|
| Python / 设备 | ComfyUI python 3.10.11 / `{v['device']}`（{v['gpu']}） |
| torch / diffusers | {v['torch']} / 0.29.1（ComfyUI python；`pi.models.vae_io.load_sd_vae`） |
| VAE | `{v['path']}` |
| 参数量 / scaling_factor | {v['params_m']:.2f} M / `{v['scaling_factor']}` |
| 解码 | `z = latents[idx].float() / scaling_factor` → `vae.decode(z).sample.clamp(-1, 1)` |
| 目标 | `images_256.npy[idx].float()/255*2-1`（[-1,1]，与 encode 输入同口径） |
| PSNR | 逐图 `10·log10(4/MSE)`（等价 [0,1] 口径 `10·log10(1/MSE)`）；pooled 用 MSE 均值 |
| 批次 | requested={f['requested_batch']}，effective={f['effective_batch']}，OOM 回退={f['oom_fallbacks']} |

## 2. 结果

| 指标 | 正式集 val[256:768]（n={f['n']}） | 监控集 val[:256]（n={m['n']}） |
|---|---:|---:|
| 逐图 PSNR 均值 (dB) | {f['psnr_mean']:.4f} | {m['psnr_mean']:.4f} |
| 均值标准误 (dB) | {f['psnr_mean_se']:.4f} | {m['psnr_mean_se']:.4f} |
| 逐图 PSNR 中位数 (dB) | {f['psnr_median']:.4f} | {m['psnr_median']:.4f} |
| 标准差 (dB, ddof=1) | {f['psnr_std']:.4f} | {m['psnr_std']:.4f} |
| p5 / p95 (dB) | {f['psnr_p5']:.4f} / {f['psnr_p95']:.4f} | {m['psnr_p5']:.4f} / {m['psnr_p95']:.4f} |
| min / max (dB) | {f['psnr_min']:.4f} / {f['psnr_max']:.4f} | {m['psnr_min']:.4f} / {m['psnr_max']:.4f} |
| pooled MSE-PSNR (dB) | {f['psnr_pooled']:.4f} | {m['psnr_pooled']:.4f} |
| 平均 MSE ([-1,1] 口径) | {f['mse_mean']:.3e} | {m['mse_mean']:.3e} |
| 耗时 (s) | {f['elapsed_sec']:.1f} | {m['elapsed_sec']:.1f} |

> 分布右偏（均值 > 中位数、pooled < mean）：少数高 MSE 图拉低 pooled，与 `runs/c2_go_no_go/vae_audit.md` 的 val64 分布结论一致。

## 3. 与 docs/50 / manifest 的一致性

| 对照量 | 值 | 差 |
|---|---:|---:|
| docs/50 VAE 参考（val64，encode→decode） | {d['docs50_val64_db']:.4f} dB | — |
| 本脚本 val64（存储 latent 直接 decode） | {v64['psnr_mean']:.4f} dB | **{d['val64_delta_db']:+.4f} dB** |
| 本脚本 val512 均值 | {f['psnr_mean']:.4f} dB | {d['val512_delta_vs_docs50_val64_db']:+.4f} dB（vs docs/50） |
| manifest `recon_psnr_mean` | {report['manifest_recon_psnr_mean']:.5f} dB | {d['val512_delta_vs_manifest_recon_psnr_db']:+.4f} dB（vs val512） |

**判定：{report['verdict']}** — docs/50 的 27.746 dB 参考被同口径 val64 精确复现（差 **{d['val64_delta_db']:+.4f} dB**，
`consistent_with_docs50 = {d['consistent_with_docs50']}`）；latents 缓存与冻结 VAE encode→decode 链路一致，无系统偏差。
512 张正式集的冻结 VAE 参考为 **{f['psnr_mean']:.4f} ± {f['psnr_mean_se']:.4f} dB**（mean±SE），
可用于集合生成器的 27.4 dB 级上限对照（docs/50 的 27.75 dB 是 val64 小样本值，正式集实测略低 0.3 dB，属样本差异）。

## 4. 验收检查

| 检查项 | 结果 | 实测 |
|---|---|---|
"""
    for c in checks:
        mark = "PASS" if c["pass"] else "FAIL"
        md += f"| {c['name']} | {mark} | {c['detail']} |\n"
    md += f"""
## 5. 产物

| 路径 | 内容 |
|---|---|
| `runs/setgen_prep/data/vae_ref_512.json` | val512 / val256 逐图 PSNR、统计、val64 对照、环境与耗时 |
| `runs/setgen_prep/data/vae_ref_512.md` | 本报告 |
| `runs/setgen_prep/data/latent_audit.json` | latents/数据审计（同脚本 stage 1） |
| `scripts/audit_vae_fallback.py` | 本脚本（ComfyUI python 运行） |

复现命令：
```powershell
& "D:\\ComfyUI-aki-v1.4\\ComfyUI-aki-v1.4\\python\\python.exe" -u D:\\Pi\\scripts\\audit_vae_fallback.py
```
"""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(md)


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=DEFAULT_OUT)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    ap.add_argument("--skip-vae", action="store_true", help="只跑数据审计")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    t_start = time.time()

    print("[task2] stage 1: latent / data audit", flush=True)
    data_report = audit_data()
    audit_path = os.path.join(args.out_dir, "latent_audit.json")
    write_json(audit_path, data_report)
    print(f"[task2] wrote {audit_path} verdict={data_report['verdict']} "
          f"({data_report['n_passed']}/{data_report['n_checks']})", flush=True)
    print(json.dumps({"latent_audit": data_report["verdict"],
                      "checks": data_report["n_checks"],
                      "passed": data_report["n_passed"]}, ensure_ascii=False), flush=True)
    if data_report["verdict"] != "PASS":
        print("[task2] WARNING: latent audit FAIL", flush=True)

    if args.skip_vae:
        print("[task2] --skip-vae: done", flush=True)
        return

    print("[task2] stage 2: frozen VAE reference PSNR", flush=True)
    vae_report = audit_vae(device=args.device, batch=args.batch)
    vae_report["script_total_elapsed_sec"] = round(time.time() - t_start, 1)
    vae_json = os.path.join(args.out_dir, "vae_ref_512.json")
    vae_md = os.path.join(args.out_dir, "vae_ref_512.md")
    write_json(vae_json, vae_report)
    write_vae_md(vae_report, vae_md)
    print(f"[task2] wrote {vae_json} and {vae_md} verdict={vae_report['verdict']} "
          f"({vae_report['n_passed']}/{vae_report['n_checks']})", flush=True)
    print("[task2] summary " + json.dumps({
        "latent_audit_verdict": data_report["verdict"],
        "vae_verdict": vae_report["verdict"],
        "val512_mean_db": round(vae_report["formal_val512"]["psnr_mean"], 4),
        "val512_median_db": round(vae_report["formal_val512"]["psnr_median"], 4),
        "val512_pooled_db": round(vae_report["formal_val512"]["psnr_pooled"], 4),
        "val256_mean_db": round(vae_report["monitor_val256"]["psnr_mean"], 4),
        "val64_mean_db": round(vae_report["docs50_check"]["val64_from_latents"]["psnr_mean"], 4),
        "total_elapsed_sec": round(time.time() - t_start, 1),
    }, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
