"""C2 重建-only Go/No-Go 统一评测（docs/49 §4）。

功能
----
1. PSNR：在 qwen15k split_v2.json 的 val 索引前 N 张（默认 512）上评测。
   - pred/target 均归一化到 [0,1]，pred 先 clamp(0,1)；
   - 逐图 PSNR = 10*log10(1/MSE_i)，报 mean ± std（样本标准差）、median/min/max；
   - pooled MSE-PSNR = -10*log10(sum(SE) / sum(pixel 数))，不是逐图 PSNR 的平均。
2. 时延：decoder-only、batch=1、fp32、warmup 20、计时 50 次；每次
   torch.cuda.synchronize() 包住；报 mean/median/p95/std/min/max；报峰值显存。
3. 重建网格：默认 8 张 val 原图与重建左右拼接，存 PNG。
4. --json：把全部指标写入 JSON；默认写到 runs/c2_go_no_go/eval_<type>_<ckpt>.json。

模型接口
--------
- c2      : pi.models.gaussian_tokenizer.GaussTokenizer
            prims = model.encode(x)（(mu, sigma, h, alpha)），rec = model.decode(prims)
- patchae : pi.models.patch_ae_256（task-2 / Lead 提供）
            tokens = model.encode(x)，rec = model.decode(tokens)

两种模型的 checkpoint 均要求含 "model"（state_dict）与 "cfg"（dict）。
若 patch_ae_256 尚未就绪，导入处会给出明确错误而不是在模块顶层崩溃。
"""
from __future__ import annotations

import argparse
import dataclasses
import datetime as _dt
import json
import math
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DEFAULT_DATA = ROOT / "runs" / "c2_go_no_go" / "images_256.npy"
DEFAULT_SPLIT = ROOT / "runs" / "real" / "qwen15k" / "split_v2.json"
DEFAULT_OUTDIR = ROOT / "runs" / "c2_go_no_go"


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args(argv=None):
    ap = argparse.ArgumentParser(
        description="C2 Go/No-Go unified evaluator: PSNR / decoder latency / recon grid (docs/49 §4).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("--ckpt", required=True, help="模型 checkpoint 路径（.pt）")
    ap.add_argument("--type", required=True, choices=["c2", "patchae"], help="模型类型")
    ap.add_argument("--data", default=str(DEFAULT_DATA), help="images_256.npy 路径")
    ap.add_argument("--split", default=str(DEFAULT_SPLIT), help="split_v2.json 路径（使用其 val 索引）")
    ap.add_argument("--limit", type=int, default=512,
                    help="取 split['val'] 前多少张评测；0 = 全部 val")
    ap.add_argument("--val-offset", type=int, default=0,
                    help="从 split['val'] 的第几个索引开始取（默认 0；若训练监控用了 val[:256]，"
                         "正式评测建议 --val-offset 256 以避免模型选择泄漏）")
    ap.add_argument("--batch-size", type=int, default=16, help="PSNR 评测 batch（不影响 latency）")
    ap.add_argument("--warmup", type=int, default=20, help="latency warmup 次数")
    ap.add_argument("--iters", type=int, default=50, help="latency 计时次数")
    ap.add_argument("--device", default="", help="cuda / cpu；默认 cuda:0（可用则）")
    ap.add_argument("--json", default="", help="JSON 输出路径（默认 runs/c2_go_no_go/eval_<tag>.json）")
    ap.add_argument("--grid", default="", help="重建网格 PNG 路径（默认 runs/c2_go_no_go/recon_grid_<tag>.png）")
    ap.add_argument("--grid-n", type=int, default=8, help="网格中图片对数")
    ap.add_argument("--skip-latency", action="store_true", help="跳过时延测量（调试用）")
    ap.add_argument("--skip-grid", action="store_true", help="跳过重建网格（调试用）")
    ap.add_argument("--allow-tf32", action="store_true",
                    help="允许 TF32。默认关闭以严格 fp32（时延更保守）")
    return ap.parse_args(argv)


# ---------------------------------------------------------------------------
# Checkpoint / model loading
# ---------------------------------------------------------------------------
def _torch_load(path: str):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:  # older torch without weights_only
        return torch.load(path, map_location="cpu")


def _clean_state_dict(sd: dict) -> dict:
    out = {}
    for k, v in sd.items():
        for prefix in ("module.", "_orig_mod."):
            if k.startswith(prefix):
                k = k[len(prefix):]
        out[k] = v
    return out


def load_checkpoint(ckpt_path: str):
    if not os.path.isfile(ckpt_path):
        raise SystemExit(f"[错误] checkpoint 不存在: {ckpt_path}")
    ck = _torch_load(ckpt_path)
    if not isinstance(ck, dict):
        raise SystemExit(f"[错误] checkpoint 不是 dict: {type(ck)}")
    sd = ck.get("model") or ck.get("state_dict") or ck.get("model_state")
    cfg = ck.get("cfg") or ck.get("config")
    if sd is None:
        raise SystemExit(
            f"[错误] {ckpt_path} 中找不到 'model'/'state_dict'。实际键: {sorted(ck.keys())}"
        )
    if cfg is None:
        raise SystemExit(f"[错误] {ckpt_path} 中找不到 'cfg'（docs/49 要求 checkpoint 含 cfg）")
    return _clean_state_dict(sd), dict(cfg), ck


def _filter_cfg(cfg_cls, raw: dict) -> dict:
    if dataclasses.is_dataclass(cfg_cls):
        names = {f.name for f in dataclasses.fields(cfg_cls)}
        return {k: v for k, v in raw.items() if k in names}
    return raw


def _import_c2():
    try:
        from pi.models.gaussian_tokenizer import GaussTokenConfig, GaussTokenizer
    except Exception as e:  # pragma: no cover - integration-time error
        raise SystemExit(
            "[错误] 无法导入 pi.models.gaussian_tokenizer（需要 task-1/Lead 提供）。\n"
            f"  底层错误: {type(e).__name__}: {e}"
        )
    return GaussTokenConfig, GaussTokenizer


def _import_patchae():
    """patch_ae_256 可能由 task-2 稍后提供；在导入处容错并兼容常见类名。"""
    try:
        from pi.models import patch_ae_256 as mod
    except Exception as e:
        raise SystemExit(
            "[错误] 无法导入 pi.models.patch_ae_256（需 task-2/Lead 提供）。\n"
            "  期望接口: cfg 类 + 模型类，model.encode(x) / model.decode(tokens)，checkpoint 含 cfg。\n"
            f"  底层错误: {type(e).__name__}: {e}"
        )
    cfg_cls = None
    model_cls = None
    for name in ("PatchAE256Config", "PatchAEConfig", "PatchAE256Cfg", "Config"):
        if hasattr(mod, name):
            cfg_cls = getattr(mod, name)
            break
    for name in ("PatchAE256", "PatchAE", "PatchAE256AE", "AutoEncoder"):
        if hasattr(mod, name):
            model_cls = getattr(mod, name)
            break
    if cfg_cls is None or model_cls is None:
        raise SystemExit(
            "[错误] pi.models.patch_ae_256 已存在但找不到预期的类名。\n"
            f"  模块属性: {sorted(a for a in dir(mod) if not a.startswith('_'))}"
        )
    return cfg_cls, model_cls


def build_model(kind: str, sd: dict, cfg_raw: dict, device: torch.device):
    if kind == "c2":
        cfg_cls, model_cls = _import_c2()
    else:
        cfg_cls, model_cls = _import_patchae()
    cfg = cfg_cls(**_filter_cfg(cfg_cls, cfg_raw))
    model = model_cls(cfg)
    try:
        model.load_state_dict(sd, strict=True)
    except RuntimeError as e:
        raise SystemExit(
            "[错误] state_dict 与模型结构不匹配（checkpoint cfg 与当前代码可能不一致）。\n"
            f"  cfg={cfg_raw}\n  底层错误: {e}"
        )
    model = model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, cfg


def model_info(model, cfg) -> dict:
    def nparams(prefix=""):
        m = model
        for part in prefix.split("."):
            if not part:
                continue
            if not hasattr(m, part):
                return None
            m = getattr(m, part)
        return int(sum(p.numel() for p in m.parameters()))

    total = nparams("")
    enc = nparams("encoder")
    dec = nparams("decoder")
    # patch_ae_256 没有 .encoder/.decoder 聚合属性，按模块名分解（仅用于报告）
    if enc is None and hasattr(model, "enc_stages"):
        enc = int(sum(p.numel() for p in model.enc_stages.parameters()))
        if hasattr(model, "to_lat"):
            enc += int(sum(p.numel() for p in model.to_lat.parameters()))
    if dec is None and hasattr(model, "dec_stages"):
        dec = int(sum(p.numel() for p in model.dec_stages.parameters()))
        for attr in ("from_lat", "mid", "out"):
            if hasattr(model, attr):
                dec += int(sum(p.numel() for p in getattr(model, attr).parameters()))

    info = {
        "n_params_total": total,
        "n_params_encoder": enc,
        "n_params_decoder": dec,
        "n_params_total_million": round((total or 0) / 1e6, 4),
    }
    try:
        info["cfg"] = dataclasses.asdict(cfg)
    except TypeError:
        info["cfg"] = dict(cfg) if isinstance(cfg, dict) else str(cfg)
    # 显式披露 docs/49 的维度口径，便于审计 K×d vs 几何量
    c = info["cfg"]
    if isinstance(c, dict) and "n_primitives" in c and "feat_dim" in c:
        K, d = int(c["n_primitives"]), int(c["feat_dim"])
        info["dimension_accounting"] = {
            "K": K, "d": d,
            "content_dims": K * d,
            "geom_dims": K * 5,
            "total_dims": K * (d + 5),
            "note": "content=K*d; geometry mu(2)+sigma(2)+alpha(1)=5 per primitive",
        }
    elif isinstance(c, dict) and ("latent_ch" in c or "n_tokens" in c):
        gh = int(c.get("grid_h", c.get("grid", 8)))
        gw = int(c.get("grid_w", c.get("grid", 8)))
        ch = int(c.get("latent_ch", c.get("token_dim", 0)))
        info["dimension_accounting"] = {
            "tokens": gh * gw, "latent_ch": ch,
            "content_dims": gh * gw * ch, "geom_dims": 0,
            "total_dims": gh * gw * ch,
        }
    return info


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
class ImageCache:
    def __init__(self, npy_path: str, indices: np.ndarray):
        if not os.path.isfile(npy_path):
            raise SystemExit(
                f"[错误] 数据缓存不存在: {npy_path}\n"
                "  先运行 scripts/_c2_prep_images.py（task-1）生成 images_256.npy。"
            )
        self.arr = np.load(npy_path, mmap_mode="r")
        if self.arr.ndim != 4 or self.arr.shape[1:] != (256, 256, 3) or self.arr.dtype != np.uint8:
            raise SystemExit(
                f"[错误] images_256.npy 形状/类型不符: shape={self.arr.shape} dtype={self.arr.dtype}；"
                "期望 (N,256,256,3) uint8。"
            )
        self.indices = np.asarray(indices, dtype=np.int64)
        if self.indices.size == 0:
            raise SystemExit("[错误] val 索引为空")
        if self.indices.min() < 0 or self.indices.max() >= len(self.arr):
            raise SystemExit(
                f"[错误] val 索引越界: min={int(self.indices.min())} max={int(self.indices.max())} "
                f"N={len(self.arr)}"
            )

    def __len__(self):
        return len(self.indices)

    def batch(self, positions) -> torch.Tensor:
        idx = self.indices[np.asarray(positions, dtype=np.int64)]
        x = np.ascontiguousarray(self.arr[idx])
        return torch.from_numpy(x).permute(0, 3, 1, 2).float().div_(255.0)


def load_val_indices(split_path: str, limit: int, offset: int = 0) -> np.ndarray:
    if not os.path.isfile(split_path):
        raise SystemExit(f"[错误] split 文件不存在: {split_path}")
    sp = json.load(open(split_path, encoding="utf-8"))
    if "val" not in sp:
        raise SystemExit(f"[错误] {split_path} 无 'val' 键")
    val = [int(i) for i in sp["val"]]
    if offset:
        val = val[int(offset):]
    if limit and limit > 0:
        val = val[:limit]
    return np.asarray(val, dtype=np.int64)


# ---------------------------------------------------------------------------
# Adapter: 统一 c2 / patchae 的 encode → decode
# ---------------------------------------------------------------------------
class TokenizerAdapter:
    def __init__(self, kind: str, model):
        self.kind = kind
        self.model = model

    @torch.inference_mode()
    def encode(self, x: torch.Tensor):
        return self.model.encode(x)

    @torch.inference_mode()
    def decode(self, prims):
        return self.model.decode(prims)

    @torch.inference_mode()
    def reconstruct(self, x: torch.Tensor) -> torch.Tensor:
        return self.model.decode(self.model.encode(x))


# ---------------------------------------------------------------------------
# PSNR
# ---------------------------------------------------------------------------
@torch.inference_mode()
def evaluate_psnr(adapter: TokenizerAdapter, cache: ImageCache, device: torch.device,
                  batch_size: int, grid_n: int = 8):
    model = adapter.model
    model.eval()
    n = len(cache)
    per_image: list[float] = []
    sse = 0.0
    n_elements = 0
    grid_rows: list[tuple[np.ndarray, np.ndarray]] = []
    t0 = time.time()
    for s in range(0, n, batch_size):
        pos = np.arange(s, min(s + batch_size, n))
        x = cache.batch(pos).to(device, non_blocking=True)
        rec = adapter.reconstruct(x)
        rec = rec.float().clamp(0.0, 1.0)
        diff = rec - x
        mse_i = diff.pow(2).mean(dim=(1, 2, 3))              # (B,) 每图 MSE
        psnr_i = -10.0 * torch.log10(mse_i.clamp_min(1e-12))
        per_image.extend(float(v) for v in psnr_i.detach().cpu().tolist())
        elems_per_img = int(x[0].numel())
        sse += float((mse_i.double() * elems_per_img).sum().item())
        n_elements += int(x.shape[0]) * elems_per_img
        if len(grid_rows) < grid_n:
            need = grid_n - len(grid_rows)
            for b in range(min(need, x.shape[0])):
                gt_u8 = (x[b].detach().cpu().permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
                rc_u8 = (rec[b].detach().cpu().permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
                grid_rows.append((gt_u8, rc_u8))
    model.eval()
    elapsed = time.time() - t0
    arr = np.asarray(per_image, dtype=np.float64)
    result = {
        "n": int(arr.size),
        "mean": float(arr.mean()) if arr.size else float("nan"),
        "std": float(arr.std(ddof=1)) if arr.size > 1 else 0.0,
        "median": float(np.median(arr)) if arr.size else float("nan"),
        "min": float(arr.min()) if arr.size else float("nan"),
        "max": float(arr.max()) if arr.size else float("nan"),
        "pooled_mse_psnr": float(-10.0 * math.log10(max(sse / max(n_elements, 1), 1e-12))),
        "pooled_mse": float(sse / max(n_elements, 1)),
        "per_image_psnr": [float(v) for v in per_image],
        "elapsed_sec": round(elapsed, 3),
        "batch_size": int(batch_size),
        "precision": "fp32",
    }
    return result, grid_rows


# ---------------------------------------------------------------------------
# Latency
# ---------------------------------------------------------------------------
def _percentile(values: list[float], q: float) -> float:
    return float(np.percentile(np.asarray(values, dtype=np.float64), q))


@torch.inference_mode()
def measure_latency(adapter: TokenizerAdapter, cache: ImageCache, device: torch.device,
                    warmup: int, iters: int):
    is_cuda = device.type == "cuda"
    model = adapter.model
    model.eval()

    x1 = cache.batch([0]).to(device, non_blocking=True)     # 第一张 eval 图
    prims = adapter.encode(x1)                              # 编码不计入 decoder-only 时延

    if is_cuda:
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    baseline_alloc = torch.cuda.memory_allocated(device) if is_cuda else 0

    # warmup
    for _ in range(warmup):
        adapter.decode(prims)
    if is_cuda:
        torch.cuda.synchronize(device)

    ts: list[float] = []
    for _ in range(iters):
        if is_cuda:
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        adapter.decode(prims)
        if is_cuda:
            torch.cuda.synchronize(device)
        ts.append((time.perf_counter() - t0) * 1000.0)

    if is_cuda:
        peak_alloc = torch.cuda.max_memory_allocated(device)
        peak_reserved = torch.cuda.max_memory_reserved(device)
        gpu_name = torch.cuda.get_device_name(device)
        gpu_total = torch.cuda.get_device_properties(device).total_memory / (1024 ** 3)
    else:
        peak_alloc = peak_reserved = 0
        gpu_name = "cpu"
        gpu_total = 0.0

    arr = np.asarray(ts, dtype=np.float64)
    result = {
        "decoder_only": True,
        "batch_size": 1,
        "precision": "fp32",
        "tf32_allowed": bool(torch.backends.cudnn.allow_tf32),
        "warmup": int(warmup),
        "iters": int(iters),
        "unit": "ms",
        "mean_ms": float(arr.mean()),
        "median_ms": float(np.median(arr)),
        "p95_ms": _percentile(ts, 95.0),
        "std_ms": float(arr.std(ddof=1)) if arr.size > 1 else 0.0,
        "min_ms": float(arr.min()),
        "max_ms": float(arr.max()),
        "all_ms": [float(v) for v in ts],
        "baseline_allocated_mb": round(baseline_alloc / (1024 ** 2), 2),
        "peak_mem_allocated_mb": round(peak_alloc / (1024 ** 2), 2),
        "peak_mem_reserved_mb": round(peak_reserved / (1024 ** 2), 2),
        "peak_delta_mb": round((peak_alloc - baseline_alloc) / (1024 ** 2), 2),
        "gpu_name": gpu_name,
        "gpu_total_mem_gib": round(gpu_total, 2),
        "device": str(device),
        "valid_for_g3_proxy": bool(is_cuda),
        "note": "decoder-only, encode 排除在外；每次计时 torch.cuda.synchronize() 包裹" if is_cuda
                else "CPU 测量，不能用于 G3 的 4090 外推",
    }
    return result


# ---------------------------------------------------------------------------
# Grid
# ---------------------------------------------------------------------------
def save_grid(rows: list[tuple[np.ndarray, np.ndarray]], out_path: str) -> str:
    from PIL import Image, ImageDraw

    if not rows:
        return ""
    tile = 256
    gap = 6
    header = 18
    w = tile * 2 + gap
    h = header + len(rows) * tile + (len(rows) - 1) * gap
    canvas = Image.new("RGB", (w, h), (245, 245, 245))
    draw = ImageDraw.Draw(canvas)
    draw.text((4, 3), "GT", fill=(20, 20, 20))
    draw.text((tile + gap + 4, 3), "Recon", fill=(20, 20, 20))
    for i, (gt, rc) in enumerate(rows):
        y = header + i * (tile + gap)
        canvas.paste(Image.fromarray(gt, mode="RGB"), (0, y))
        canvas.paste(Image.fromarray(rc, mode="RGB"), (tile + gap, y))
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    canvas.save(out_path)
    return out_path


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main(argv=None):
    args = parse_args(argv)
    torch.backends.cudnn.allow_tf32 = bool(args.allow_tf32)
    torch.backends.cuda.matmul.allow_tf32 = bool(args.allow_tf32)

    if args.device:
        device = torch.device(args.device)
    else:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("[错误] 指定了 cuda 但 torch.cuda.is_available()=False")

    sd, cfg_raw, ck_meta = load_checkpoint(args.ckpt)
    model, cfg = build_model(args.type, sd, cfg_raw, device)
    adapter = TokenizerAdapter(args.type, model)
    info = model_info(model, cfg)
    info["checkpoint_meta"] = {k: ck_meta[k] for k in ("step", "val_psnr", "epoch") if k in ck_meta}

    indices = load_val_indices(args.split, args.limit, args.val_offset)
    cache = ImageCache(args.data, indices)
    print(f"[ckpt] {args.ckpt}  type={args.type}  step={ck_meta.get('step', '?')}")
    print(f"[model] params={info['n_params_total_million']}M  "
          f"decoder={((info['n_params_decoder'] or 0) / 1e6):.3f}M  cfg={info['cfg']}")
    print(f"[data] {args.data}  n={len(cache)}  "
          f"(val[{args.val_offset}:{args.val_offset + args.limit if args.limit else 'end'}] of split)")

    tag = f"{args.type}_{Path(args.ckpt).stem}"
    outdir = DEFAULT_OUTDIR
    json_path = args.json or str(outdir / f"eval_{tag}.json")
    grid_path = args.grid or str(outdir / f"recon_grid_{tag}.png")

    registry = {
        "schema": "c2_go_no_go_eval/v1",
        "generated_at": _dt.datetime.now().astimezone().isoformat(),
        "protocol": "docs/49_C2重建GoNoGo_预注册.md §4",
        "ckpt": os.path.abspath(args.ckpt),
        "type": args.type,
        "model": info,
        "data": {
            "npy": os.path.abspath(args.data),
            "split": os.path.abspath(args.split),
            "split_key": "val",
            "n_val_total": len(json.load(open(args.split, encoding="utf-8"))["val"]),
            "limit": args.limit,
            "val_offset": args.val_offset,
            "n_eval": len(cache),
            "indices": [int(i) for i in indices],
        },
        "env": {
            "device": str(device),
            "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "python": platform.python_version(),
            "numpy": np.__version__,
            "platform": platform.platform(),
        },
        "args": {k: v for k, v in vars(args).items()},
    }

    print("[psnr] evaluating ...", flush=True)
    psnr, grid_rows = evaluate_psnr(adapter, cache, device, args.batch_size, args.grid_n)
    registry["psnr"] = psnr
    print(f"[psnr] mean={psnr['mean']:.3f} +- {psnr['std']:.3f} dB  "
          f"median={psnr['median']:.3f}  pooled={psnr['pooled_mse_psnr']:.3f} dB  n={psnr['n']}")

    if not args.skip_latency:
        print("[latency] measuring decoder-only ...", flush=True)
        lat = measure_latency(adapter, cache, device, args.warmup, args.iters)
        registry["latency"] = lat
        print(f"[latency] mean={lat['mean_ms']:.3f} ms  median={lat['median_ms']:.3f} ms  "
              f"p95={lat['p95_ms']:.3f} ms  peak={lat['peak_mem_allocated_mb']:.1f} MB"
              f"  ({lat['gpu_name']})")
    else:
        registry["latency"] = {"skipped": True}

    if not args.skip_grid:
        gp = save_grid(grid_rows, grid_path)
        registry["grid"] = {"path": os.path.abspath(gp), "n": len(grid_rows),
                            "source": "first N eval images, GT | Recon"}
        print(f"[grid] {gp}  ({len(grid_rows)} pairs)")

    os.makedirs(os.path.dirname(os.path.abspath(json_path)), exist_ok=True)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(registry, f, ensure_ascii=False, indent=2)
    print(f"[json] {json_path}")

    # 简短的 G1/G3 对照（仅打印，不自动裁决 G2）
    lines = ["", "== G1/G3 quick look =="]
    if "psnr" in registry:
        lines.append(f"G1 mean PSNR = {psnr['mean']:.3f} dB (gate >= 30.0)")
    if registry.get("latency", {}).get("valid_for_g3_proxy"):
        lines.append(f"G3 decoder median = {registry['latency']['median_ms']:.3f} ms (gate < 20 ms on 4090-class)")
    print("\n".join(lines))
    return registry


if __name__ == "__main__":
    main()
