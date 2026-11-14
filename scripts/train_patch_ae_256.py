"""训练 docs/49 的 256² patch AE 基线（8×8 token 网格）。

数据：runs/c2_go_no_go/images_256.npy（N,256,256,3 uint8，行序与 qwen15k manifest 一致）
      + split_v2.json 的 train/val 索引；val 固定取前 256 张做训练期监控。
损失：L1 + 0.5·gradient + 0.5·MSE（gradient 定义同 pi/models/patch_ae.py）。
优化：AdamW lr=5e-4 wd=0.01，cosine + 500 warmup，bf16 autocast（forward），grad clip 1.0。
日志：每 eval-every（默认 500）步在 val 上算逐图 PSNR mean/std 与 pooled MSE-PSNR，CSV 记录；
      保存 best/last 权重 + summary.json。

冒烟：--smoke 会默认降到 300 步 / batch 4 / 前 128 张训练图 / 每 100 步 eval。

用法：
  python scripts/train_patch_ae_256.py --smoke --out D:\Pi\runs\c2_go_no_go\patchae_smoke
  python scripts/train_patch_ae_256.py --latent_ch 64 --width 64 --steps 12000 --batch 16
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from dataclasses import asdict

import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from pi.models.patch_ae_256 import PatchAE256, PatchAE256Config, gradient_loss  # noqa: E402
from pi.utils.common import set_seed  # noqa: E402


# ---------------------------------------------------------------------------
# 数据读取：优先 memmap npy；缓存缺失时可用 manifest 现读（冒烟/调试）
# ---------------------------------------------------------------------------
class NpyImageCache:
    """按索引从 (N,256,256,3) uint8 npy memmap 取图。"""

    def __init__(self, path: str, indices):
        self.path = path
        self.arr = np.load(path, mmap_mode="r")
        if self.arr.ndim != 4 or self.arr.shape[1:] != (256, 256, 3):
            raise ValueError(f"{path}: 期望 (N,256,256,3)，实际 {self.arr.shape}")
        idx = [int(i) for i in indices if 0 <= int(i) < len(self.arr)]
        if len(idx) == 0:
            raise RuntimeError(f"{path}: 索引全部越界（文件只有 {len(self.arr)} 行）")
        if len(idx) != len(indices):
            print(f"[data] 警告: {path} 只有 {len(self.arr)} 行，索引裁剪 {len(indices)} -> {len(idx)}",
                  flush=True)
        self.indices = np.asarray(idx, dtype=np.int64)

    def __len__(self) -> int:
        return len(self.indices)

    def batch(self, positions: np.ndarray) -> torch.Tensor:
        rows = self.indices[np.asarray(positions, dtype=np.int64)]
        x = np.ascontiguousarray(self.arr[rows])          # (b,256,256,3) uint8
        return torch.from_numpy(x).permute(0, 3, 1, 2).float().div_(255.0)


class ManifestImageCache:
    """直接从 manifest.paths 读 1024² 源图，中心裁方 + bicubic 到 256²（与缓存预处理一致）。

    仅用于 images_256.npy 尚未生成时的冒烟；图片解码结果会缓存，避免重复读盘。
    """

    def __init__(self, manifest_path: str, indices, size: int = 256):
        from PIL import Image  # 延迟导入，正式训练不需要

        self._Image = Image
        man = json.load(open(manifest_path, encoding="utf-8"))
        self.paths = list(man["paths"])
        idx = [int(i) for i in indices if 0 <= int(i) < len(self.paths)]
        if len(idx) == 0:
            raise RuntimeError(f"{manifest_path}: 索引全部越界（manifest 只有 {len(self.paths)} 行）")
        self.indices = idx
        self.size = int(size)
        self._cache: dict[int, np.ndarray] = {}

    def __len__(self) -> int:
        return len(self.indices)

    def _load(self, i: int) -> np.ndarray:
        arr = self._cache.get(i)
        if arr is None:
            im = self._Image.open(self.paths[i]).convert("RGB")
            w, h = im.size
            s = min(w, h)
            left, top = (w - s) // 2, (h - s) // 2
            im = im.crop((left, top, left + s, top + s)).resize((self.size, self.size),
                                                                 self._Image.BICUBIC)
            arr = np.asarray(im, dtype=np.uint8)
            self._cache[i] = arr
        return arr

    def batch(self, positions: np.ndarray) -> torch.Tensor:
        arr = np.stack([self._load(self.indices[int(p)]) for p in positions], axis=0)
        return torch.from_numpy(arr).permute(0, 3, 1, 2).float().div_(255.0)


def build_cache(data_path: str, manifest_path: str, indices):
    """--data 指向 .npy 且存在 → memmap；否则回退 manifest 现读。"""
    if data_path.lower().endswith(".json"):
        print(f"[data] 使用 manifest: {data_path}", flush=True)
        return ManifestImageCache(data_path, indices)
    if os.path.exists(data_path):
        print(f"[data] 使用 npy memmap: {data_path}", flush=True)
        return NpyImageCache(data_path, indices)
    print(f"[data] 缓存不存在: {data_path}，回退 manifest: {manifest_path}", flush=True)
    return ManifestImageCache(manifest_path, indices)


# ---------------------------------------------------------------------------
# 评估
# ---------------------------------------------------------------------------
@torch.no_grad()
def evaluate(model: PatchAE256, cache, positions: np.ndarray, dev: torch.device,
             max_n: int = 256, batch: int = 8):
    """返回 (逐图 PSNR 均值, std, pooled MSE-PSNR)。"""
    model.eval()
    psnrs: list[torch.Tensor] = []
    se, npx = 0.0, 0
    n = min(len(positions), int(max_n))
    for s in range(0, n, batch):
        pos = positions[s:s + batch]
        x = cache.batch(pos).to(dev, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
            rec = model(x)
        rec = rec.float().clamp(0.0, 1.0)
        diff = rec - x
        mse_i = diff.pow(2).mean(dim=(1, 2, 3))
        psnrs.append(-10.0 * torch.log10(mse_i.clamp_min(1e-12)))
        se += float(diff.pow(2).sum().item())
        npx += int(diff.numel())
    model.train()
    p = torch.cat(psnrs) if psnrs else torch.zeros(1)
    mean = float(p.mean().item())
    std = float(p.std(unbiased=False).item()) if p.numel() > 1 else 0.0
    pooled = float(-10.0 * np.log10(max(se / max(npx, 1), 1e-12)))
    return mean, std, pooled


@torch.no_grad()
def latent_stats(model: PatchAE256, cache, dev: torch.device, max_n: int = 1024, batch: int = 64):
    """在最多 max_n 张训练图上统计逐 channel latent 均值/标准差（供下游生成器归一化）。"""
    model.eval()
    zs = []
    for s in range(0, min(len(cache), max_n), batch):
        pos = np.arange(s, min(s + batch, min(len(cache), max_n)))
        x = cache.batch(pos).to(dev, non_blocking=True)
        zs.append(model.encode(x).float().cpu())
    model.train()
    z = torch.cat(zs, 0)
    mu = z.mean(dim=(0, 1))
    sd = z.std(dim=(0, 1)).clamp_min(1e-4)
    return mu, sd


def save_recon_grid(model: PatchAE256, cache, dev: torch.device, path: str, n: int = 8):
    try:
        from PIL import Image
    except Exception as e:  # pragma: no cover
        print(f"[grid] 跳过（PIL 不可用: {e}）", flush=True)
        return
    model.eval()
    pos = np.arange(min(n, len(cache)))
    x = cache.batch(pos).to(dev)
    with torch.no_grad():
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
            rec = model(x)
    rec = rec.float().clamp(0, 1).cpu()
    rows = []
    for i in range(len(pos)):
        o = (x[i].cpu().permute(1, 2, 0).numpy() * 255).astype(np.uint8)
        r = (rec[i].permute(1, 2, 0).numpy() * 255).astype(np.uint8)
        rows.append(np.concatenate([o, r], axis=1))
    Image.fromarray(np.concatenate(rows, 0)).save(path)
    print(f"[grid] saved {path}", flush=True)


# ---------------------------------------------------------------------------
# 主训练循环
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=str, default=r"D:\Pi\runs\c2_go_no_go\images_256.npy")
    ap.add_argument("--split-json", type=str, default=r"D:\Pi\runs\real\qwen15k\split_v2.json")
    ap.add_argument("--manifest", type=str, default=r"D:\Pi\runs\real\qwen15k\manifest.json",
                    help="--data 缓存缺失时回退现读的 manifest")
    ap.add_argument("--latent_ch", type=int, default=64)
    ap.add_argument("--width", type=int, default=48)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--limit", type=int, default=0, help="只用前 N 张 train 图（调试/冒烟）")
    ap.add_argument("--out", type=str, default=r"D:\Pi\runs\c2_go_no_go\ckpt_patchae_8x8_c64")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--save-every", type=int, default=2000)
    ap.add_argument("--val-limit", type=int, default=256)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--w-mse", type=float, default=1.0)
    ap.add_argument("--w-l1", type=float, default=0.1)
    ap.add_argument("--w-grad", type=float, default=0.0)
    ap.add_argument("--resume", type=str, default="", help="从 model_last.pt 恢复权重并继续到 --steps")
    ap.add_argument("--smoke", action="store_true", help="快速冒烟：300 步 / batch 4 / 128 图 / 每 100 步 eval")
    args = ap.parse_args()

    if args.smoke:
        if args.steps == 12000:
            args.steps = 300
        if args.batch == 16:
            args.batch = 4
        if args.limit == 0:
            args.limit = 128
        if args.eval_every == 500:
            args.eval_every = 100
        if args.save_every == 2000:
            args.save_every = 150

    set_seed(args.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out, exist_ok=True)
    print(f"device={dev}  args={vars(args)}", flush=True)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    split = json.load(open(args.split_json, encoding="utf-8"))
    tr_idx = [int(i) for i in split["train"]]
    va_idx = [int(i) for i in split["val"]]
    if args.limit:
        tr_idx = tr_idx[: args.limit]
    va_idx = va_idx[: args.val_limit]
    train_cache = build_cache(args.data, args.manifest, tr_idx)
    val_cache = build_cache(args.data, args.manifest, va_idx)
    val_pos = np.arange(len(val_cache))
    print(f"train={len(train_cache)}  val={len(val_cache)}", flush=True)

    cfg = PatchAE256Config(image_size=256, latent_ch=args.latent_ch, width=args.width)
    model = PatchAE256(cfg).to(dev)
    n_total = model.num_parameters()
    n_enc = sum(p.numel() for p in model.enc_stages.parameters()) + sum(
        p.numel() for p in model.to_lat.parameters())
    n_dec = n_total - n_enc
    print(f"PatchAE256 params={n_total/1e6:.3f}M (enc {n_enc/1e6:.3f}M / dec {n_dec/1e6:.3f}M)  "
          f"latent={model.n_tokens}×{args.latent_ch}={model.latent_dim}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    warmup = min(int(args.warmup), max(10, args.steps // 10))

    def lr_at(step: int) -> float:
        if step < warmup:
            return args.lr * (step + 1) / warmup
        t = (step - warmup) / max(1, args.steps - warmup)
        return args.lr * 0.5 * (1.0 + float(np.cos(np.pi * min(t, 1.0))))

    log_path = os.path.join(args.out, "train_log.csv")
    with open(log_path, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(["step", "train_loss", "lr", "val_psnr_mean", "val_psnr_std",
                                "val_psnr_pooled", "sec", "peak_vram_mb", "it_per_s"])

    rng = np.random.RandomState(args.seed)
    perm = rng.permutation(len(train_cache))
    cursor = 0
    best = -float("inf")
    best_step = 0
    start_step = 0
    if args.resume and os.path.exists(args.resume):
        ck = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        start_step = int(ck.get("step", 0))
        best = float(ck.get("val_psnr", best))
        print(f"[resume] {args.resume} @ step {start_step} best {best:.3f}", flush=True)
    last_val = (float("nan"), float("nan"), float("nan"))
    loss_acc, loss_n = 0.0, 0
    t0 = time.time()
    model.train()

    for step in range(start_step + 1, int(args.steps) + 1):
        lr = lr_at(step - 1)
        for g in opt.param_groups:
            g["lr"] = lr
        if cursor + args.batch > len(perm):
            rng = np.random.RandomState(args.seed + step)
            perm = rng.permutation(len(train_cache))
            cursor = 0
        pos = perm[cursor:cursor + args.batch]
        cursor += args.batch
        xb = train_cache.batch(pos).to(dev, non_blocking=True)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
            rec = model(xb)
        rec = rec.float()
        loss = (args.w_mse * F.mse_loss(rec, xb) + args.w_l1 * F.l1_loss(rec, xb)
                + args.w_grad * gradient_loss(rec, xb))

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        loss_acc += float(loss.item())
        loss_n += 1
        if step % 50 == 0:
            el = time.time() - t0
            print(f"step {step}/{args.steps} loss {loss_acc/max(loss_n,1):.4f} "
                  f"lr {lr:.2e} {step/max(el,1e-9):.2f} it/s", flush=True)

        if step % args.eval_every == 0 or step == args.steps:
            tr_loss = loss_acc / max(loss_n, 1)
            loss_acc, loss_n = 0.0, 0
            ps, pstd, pooled = evaluate(model, val_cache, val_pos, dev, max_n=args.val_limit)
            last_val = (ps, pstd, pooled)
            sec = time.time() - t0
            peak = (torch.cuda.max_memory_allocated() / 1024 ** 2) if dev.type == "cuda" else 0.0
            print(f"[eval] step {step} val {ps:.3f}±{pstd:.3f} dB  pooled {pooled:.3f} dB | "
                  f"loss {tr_loss:.4f} | {step/max(sec,1e-9):.2f} it/s | peak {peak:.0f} MB",
                  flush=True)
            with open(log_path, "a", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow([step, round(tr_loss, 6), f"{lr:.3e}", round(ps, 4),
                                        round(pstd, 4), round(pooled, 4), round(sec, 1),
                                        round(peak, 1), round(step / max(sec, 1e-9), 3)])
            if ps > best:
                best, best_step = ps, step
                torch.save({"model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                            "cfg": asdict(cfg), "step": step, "val_psnr": ps,
                            "val_psnr_pooled": pooled, "kind": "patchae256",
                            "args": vars(args)}, os.path.join(args.out, "patchae_best.pt"))
        if step % args.save_every == 0 and step != args.steps:
            torch.save({"model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                        "cfg": asdict(cfg), "step": step, "val_psnr": best,
                        "kind": "patchae256", "args": vars(args)},
                       os.path.join(args.out, "patchae_last.pt"))

    # ---- final: latent stats + last ckpt + summary + recon grid ----
    mu, sd = latent_stats(model, train_cache, dev, max_n=min(len(train_cache), 1024))
    torch.save({"model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "cfg": asdict(cfg), "step": args.steps, "val_psnr": last_val[0],
                "val_psnr_pooled": last_val[2], "stats": (mu, sd), "kind": "patchae256",
                "args": vars(args)}, os.path.join(args.out, "patchae_last.pt"))

    elapsed = time.time() - t0
    peak = (torch.cuda.max_memory_allocated() / 1024 ** 2) if dev.type == "cuda" else 0.0
    summary = {
        "params_total": n_total, "params_enc": n_enc, "params_dec": n_dec,
        "latent_ch": args.latent_ch, "width": args.width,
        "n_tokens": model.n_tokens, "latent_dim": model.latent_dim,
        "steps": args.steps, "batch": args.batch, "lr": args.lr, "seed": args.seed,
        "train_images": len(train_cache), "val_images": len(val_cache),
        "elapsed_sec": round(elapsed, 1), "it_per_s": round(args.steps / max(elapsed, 1e-9), 3),
        "peak_vram_mb": round(peak, 1),
        "best_val_psnr": best, "best_step": best_step,
        "last_val_psnr": last_val[0], "last_val_psnr_std": last_val[1],
        "last_val_psnr_pooled": last_val[2],
    }
    with open(os.path.join(args.out, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"done. best {best:.3f} dB @ {best_step} | last {last_val[0]:.3f} dB | "
          f"{summary['it_per_s']:.2f} it/s | peak {peak:.0f} MB | out {args.out}", flush=True)
    save_recon_grid(model, val_cache, dev, os.path.join(args.out, "recon_grid.png"))


if __name__ == "__main__":
    main()
