"""在真实风格图的 VAE latent 上训练 π 骨干（流匹配）。

当前阶段：**只训 π，无条件**（文本给常数零向量；文本算子/g_c 保留但不监督）。
目的：先看 π 架构在真实图上能不能训、出什么图、要多久，再决定是否上文本/扩大数据。

用法（建议用 ComfyUI 的 python；它同时有 torch+cuda，方便后续解码）：
    $CP D:\\Pi\\scripts\\train_pi_real.py --data D:\\Pi\\runs\\real\\guofeng\\latents.npy ^
        --out D:\\Pi\\runs\\real\\guofeng\\pi --steps 3000 --batch 32 --width 384 --depth 8

汇报规则（用户要求）：若按实测 it/s 外推，单次训练 > 10 小时，则打印 WARNING 并停止，
以便上报（--max_hours 可调）。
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
from pi.models.arms_v2 import ArmConfig, build_arm, count_params
from pi.models.latent_patch import patchify, unpatchify
from pi.utils.common import EMA, set_seed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=r"D:\Pi\runs\real\guofeng\latents.npy")
    ap.add_argument("--manifest", default="")
    ap.add_argument("--out", default=r"D:\Pi\runs\real\guofeng\pi")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--width", type=int, default=384)
    ap.add_argument("--depth", type=int, default=8)
    ap.add_argument("--heads", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max_hours", type=float, default=10.0)
    ap.add_argument("--limit", type=int, default=0, help="只用前 N 张做 overfit 诊断；0=全部")
    ap.add_argument("--ema_decay", type=float, default=0.999)
    ap.add_argument("--log_every", type=int, default=50)
    args = ap.parse_args()

    set_seed(args.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out, exist_ok=True)

    manifest_path = args.manifest or os.path.join(os.path.dirname(args.data), "manifest.json")
    with open(manifest_path, "r", encoding="utf-8") as f:
        man = json.load(f)
    cmean = torch.tensor(man["latent_channel_mean"]).view(1, 4, 1, 1)
    cstd = torch.tensor(man["latent_channel_std"]).view(1, 4, 1, 1)
    print(f"data={args.data}  N={man['n']}  size={man['size']}  reconPSNR={man.get('recon_psnr_mean')}")

    L = torch.from_numpy(np.load(args.data)).float()          # (N,4,32,32)
    Ln = (L - cmean) / cstd                                   # 逐通道标准化
    Tok = patchify(Ln)                                        # (N,64,64)
    if args.limit and args.limit > 0:
        Tok = Tok[:args.limit]
        print(f"[overfit-diag] 只用前 {args.limit} 张")
    print("tokens", tuple(Tok.shape), "mean", float(Tok.mean()), "std", float(Tok.std()))
    Tok = Tok.to(dev)
    N = Tok.shape[0]

    cfg = ArmConfig(n_tokens=64, token_dim=64, text_dim=768, text_len=1,
                    width=args.width, depth=args.depth, heads=args.heads)
    model = build_arm("pi", cfg).to(dev)
    print(f"pi params = {count_params(model)/1e6:.2f}M  (w{args.width} L{args.depth} h{args.heads})")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01, fused=(dev.type == "cuda"))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps)
    ema = EMA(model, decay=args.ema_decay)
    null_text = torch.zeros(args.batch, 1, cfg.text_dim, device=dev)

    loss_hist = []
    t0 = time.time()
    its = None
    stopped_for_time = False
    step = 0
    while step < args.steps:
        idx = torch.randint(0, N, (args.batch,), device=dev)
        z1 = Tok[idx]
        z0 = torch.randn_like(z1)
        t = torch.sigmoid(torch.randn(args.batch, device=dev) * 1.0).clamp(1e-3, 1 - 1e-3)
        tt = t[:, None, None]
        zt = (1 - tt) * z0 + tt * z1
        target = z1 - z0

        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
            v = model(zt, t, null_text)
        loss = F.mse_loss(v.float(), target)

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        ema.update(model)
        step += 1
        loss_hist.append(float(loss.detach()))

        if step % args.log_every == 0 or step == 1:
            el = time.time() - t0
            its = step / el
            eta_h = (args.steps - step) / max(its, 1e-9) / 3600.0
            print(f"step {step:6d}/{args.steps}  loss {np.mean(loss_hist[-args.log_every:]):.4f}  "
                  f"{el:6.0f}s  {its:.2f} it/s  ETA_total≈{args.steps/max(its,1e-9)/3600:.2f}h")
            if step >= 3 * args.log_every and its:
                proj_h = args.steps / its / 3600.0
                if proj_h > args.max_hours:
                    print(f"\n!! WARNING: 实测 {its:.2f} it/s → 单次 {args.steps} 步预计 {proj_h:.1f}h "
                          f"> {args.max_hours}h。按约定停止并上报。")
                    stopped_for_time = True
                    break

    # 保存（EMA 权重优先）
    ema.store(model); ema.copy_to(model)
    ckpt = {"model": model.state_dict(), "cfg": cfg.__dict__,
            "data_manifest": man, "steps_done": step, "args": vars(args)}
    torch.save(ckpt, os.path.join(args.out, "pi.pt"))
    with open(os.path.join(args.out, "loss.csv"), "w", encoding="utf-8") as f:
        f.write("step,loss\n")
        for i, l in enumerate(loss_hist, 1):
            f.write(f"{i},{l:.6f}\n")

    dt = time.time() - t0
    proj_h = args.steps / (step / dt) / 3600.0 if step else float("nan")
    print(f"\nsaved {args.out}\\pi.pt  ({step} steps in {dt:.0f}s, {step/dt:.2f} it/s, "
          f"projected full {args.steps} steps ≈ {proj_h:.2f}h)")
    print("RESULT:", "STOPPED_OVER_TIME" if stopped_for_time else "OK")


if __name__ == "__main__":
    main()
