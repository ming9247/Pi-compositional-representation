"""Train the C2 Gaussian-primitive tokenizer (reconstruction-only) on 256² images.

docs/49 protocol: same data / steps / batch / loss as the patch-AE baseline.
Loss = L1 + 0.5*gradient + 0.5*MSE.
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
from pi.models.gaussian_tokenizer import (  # noqa: E402
    GaussTokenConfig, GaussTokenizer, gradient_loss,
)
from pi.utils.common import set_seed  # noqa: E402


class ImageCache:
    def __init__(self, path: str, indices):
        self.arr = np.load(path, mmap_mode="r")
        self.indices = np.asarray(indices, dtype=np.int64)

    def __len__(self):
        return len(self.indices)

    def batch(self, pos: np.ndarray):
        idx = self.indices[pos]
        x = np.ascontiguousarray(self.arr[idx])           # (b,256,256,3) uint8
        t = torch.from_numpy(x).permute(0, 3, 1, 2).float().div_(255.0)
        return t


@torch.no_grad()
def evaluate(model, cache, val_pos, dev, max_n=256, batch=8):
    model.eval()
    tot_psnr, tot_n, sq = 0.0, 0, 0.0
    px = 0.0
    for s in range(0, min(len(val_pos), max_n), batch):
        pos = val_pos[s:s + batch]
        x = cache.batch(pos).to(dev, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            rec = model(x)
        rec = rec.float().clamp(0, 1)
        mse = ((rec - x) ** 2).mean(dim=(1, 2, 3))
        tot_psnr += float((-10.0 * torch.log10(mse.clamp_min(1e-12))).sum().item())
        sq += float(mse.sum().item())
        tot_n += x.shape[0]
        px += x.shape[0]
    model.train()
    mean_psnr = tot_psnr / max(tot_n, 1)
    pooled = float(-10.0 * np.log10(max(sq / max(tot_n, 1), 1e-12)))
    return mean_psnr, pooled


class EMA:
    def __init__(self, model, decay=0.999):
        self.decay = decay
        self.shadow = {k: v.detach().float().clone() for k, v in model.state_dict().items()
                       if v.dtype.is_floating_point}

    @torch.no_grad()
    def update(self, model):
        for k, v in model.state_dict().items():
            if k in self.shadow:
                self.shadow[k].mul_(self.decay).add_(v.detach().float(), alpha=1 - self.decay)

    def copy_to(self, model):
        sd = model.state_dict()
        for k, v in self.shadow.items():
            if k in sd:
                sd[k].copy_(v)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=r"D:\Pi\runs\c2_go_no_go\images_256.npy")
    ap.add_argument("--split-json", default=r"D:\Pi\runs\real\qwen15k\split_v2.json")
    ap.add_argument("--out", default=r"D:\Pi\runs\c2_go_no_go\ckpt_c2_k256_d16")
    ap.add_argument("--k", type=int, default=256)
    ap.add_argument("--feat-dim", type=int, default=11)
    ap.add_argument("--splat-grid", type=int, default=16)
    ap.add_argument("--enc-width", type=int, default=64)
    ap.add_argument("--enc-grid", type=int, default=16)
    ap.add_argument("--enc-blocks", type=int, default=2)
    ap.add_argument("--dec-width", type=int, default=128)
    ap.add_argument("--dec-blocks", type=int, default=2)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0, help="limit train images (debug)")
    ap.add_argument("--val-limit", type=int, default=256)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--save-every", type=int, default=2000)
    ap.add_argument("--w-mse", type=float, default=1.0)
    ap.add_argument("--w-l1", type=float, default=0.1)
    ap.add_argument("--w-grad", type=float, default=0.0)
    ap.add_argument("--resume", type=str, default="")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    if args.smoke:
        args.steps = min(args.steps, 300)
        args.eval_every = min(args.eval_every, 100)
        args.save_every = min(args.save_every, 150)
        args.limit = args.limit or 128

    set_seed(args.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out, exist_ok=True)
    print(f"device={dev} args={vars(args)}", flush=True)

    split = json.load(open(args.split_json, encoding="utf-8"))
    tr_idx = list(split["train"])
    va_idx = list(split["val"])
    if args.limit:
        tr_idx = tr_idx[: args.limit]
    train_cache = ImageCache(args.data, tr_idx)
    val_cache = ImageCache(args.data, va_idx[: args.val_limit])
    val_pos = np.arange(len(val_cache))
    print(f"train={len(train_cache)} val={len(val_cache)}", flush=True)

    cfg = GaussTokenConfig(
        n_primitives=args.k, feat_dim=args.feat_dim, splat_grid=args.splat_grid,
        enc_width=args.enc_width, enc_grid=args.enc_grid, enc_blocks=args.enc_blocks,
        dec_width=args.dec_width, dec_blocks=args.dec_blocks,
    )
    model = GaussTokenizer(cfg).to(dev)
    nparam = sum(p.numel() for p in model.parameters()) / 1e6
    nenc = sum(p.numel() for p in model.encoder.parameters()) / 1e6
    ndec = sum(p.numel() for p in model.decoder.parameters()) / 1e6
    print(f"params={nparam:.3f}M (enc {nenc:.3f}M / dec {ndec:.3f}M) "
          f"total_dim={cfg.latent_dim} (content {cfg.content_dim} + geom {cfg.geom_dim})", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    warmup = min(500, max(50, args.steps // 20))

    def lr_at(step):
        if step < warmup:
            return args.lr * (step + 1) / warmup
        t = (step - warmup) / max(1, args.steps - warmup)
        return args.lr * 0.5 * (1 + np.cos(np.pi * min(t, 1.0)))

    ema = EMA(model, 0.999)
    log_path = os.path.join(args.out, "train_log.csv")
    with open(log_path, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(["step", "loss", "lr", "val_psnr", "val_pooled_psnr",
                                "val_ema_psnr", "val_ema_pooled", "sec"])

    perm = np.random.RandomState(args.seed).permutation(len(train_cache))
    cursor = 0
    best = -1e9
    best_ema = -1e9
    start_step = 0
    if args.resume and os.path.exists(args.resume):
        ck = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        start_step = int(ck.get("step", 0))
        best = float(ck.get("val_psnr", best))
        print(f"[resume] {args.resume} @ step {start_step} best {best:.3f}", flush=True)
    loss_acc, loss_n = 0.0, 0
    t0 = time.time()
    model.train()
    for step in range(start_step + 1, args.steps + 1):
        lr = lr_at(step - 1)
        for g in opt.param_groups:
            g["lr"] = lr
        if cursor + args.batch > len(perm):
            perm = np.random.RandomState(args.seed + step).permutation(len(train_cache))
            cursor = 0
        pos = perm[cursor:cursor + args.batch]
        cursor += args.batch
        xb = train_cache.batch(pos).to(dev, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            rec = model(xb)
            loss = (args.w_mse * F.mse_loss(rec, xb) + args.w_l1 * F.l1_loss(rec, xb)
                    + args.w_grad * gradient_loss(rec, xb))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        ema.update(model)
        loss_acc += float(loss.item())
        loss_n += 1

        if step % 50 == 0:
            print(f"step {step}/{args.steps} loss {loss_acc/loss_n:.4f} lr {lr:.2e} "
                  f"{step/(time.time()-t0):.2f} it/s", flush=True)
            loss_acc, loss_n = 0.0, 0
        if step % args.eval_every == 0 or step == args.steps:
            ps, pp = evaluate(model, val_cache, val_pos, dev, max_n=args.val_limit)
            # EMA evaluation
            backup = {k: v.detach().clone() for k, v in model.state_dict().items()}
            ema.copy_to(model)
            eps, epp = evaluate(model, val_cache, val_pos, dev, max_n=args.val_limit)
            model.load_state_dict(backup)
            with open(log_path, "a", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow([step, round(loss_acc if loss_n else 0, 5), f"{lr:.2e}",
                                        round(ps, 4), round(pp, 4), round(eps, 4), round(epp, 4),
                                        round(time.time() - t0, 1)])
            print(f"[eval] step {step} val {ps:.3f} dB pooled {pp:.3f} | EMA {eps:.3f} / {epp:.3f}",
                  flush=True)
            for tag, val, mdl_sd in (("", ps, None), ("_ema", eps, None)):
                target = best if tag == "" else best_ema
                if val > target:
                    sd = model.state_dict() if tag == "" else None
                    if tag == "":
                        save_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                    else:
                        save_sd = {k: v.cpu().clone() for k, v in ema.shadow.items()}
                    torch.save({"model": save_sd, "cfg": asdict(cfg), "step": step,
                                "val_psnr": val, "args": vars(args)},
                               os.path.join(args.out, f"model_best{tag}.pt"))
                    if tag == "":
                        best = val
                    else:
                        best_ema = val
        if step % args.save_every == 0 and step != args.steps:
            torch.save({"model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                        "cfg": asdict(cfg), "step": step, "val_psnr": best, "args": vars(args)},
                       os.path.join(args.out, "model_last.pt"))
    torch.save({"model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "cfg": asdict(cfg), "step": args.steps, "val_psnr": best, "args": vars(args)},
               os.path.join(args.out, "model_last.pt"))
    print(f"done. best={best:.3f} best_ema={best_ema:.3f} out={args.out}", flush=True)


if __name__ == "__main__":
    main()
