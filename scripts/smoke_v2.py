"""v2 三臂骨干冒烟测试：不依赖真实 VAE/数据集，只验证形状、梯度、数值稳定与 200 步可训。

用法：
    D:\\Pi\\.venv\\Scripts\\python.exe D:\\Pi\\scripts\\smoke_v2.py
    ... --arm pi --steps 200 --batch 16
    ... --arm all            # 默认，三臂依次跑

为什么用合成数据：本步骤只证明"三臂代码能跑通、能训练"，与真实 500 张写真无关。
真实数据/VAE/CLIP 接入是 E0 的事（见 docs/07 §7）。
"""

from __future__ import annotations

import argparse
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, r"D:\Pi")
from pi.models.arms_v2 import ArmConfig, build_arm, count_params
from pi.utils.common import set_seed


def _finite(x: torch.Tensor) -> bool:
    return bool(torch.isfinite(x).all().item())


def make_synthetic(cfg: ArmConfig, n_pool: int, device):
    """造一个有限"数据集"的潜 token 池 + 文本池 + 概念标签池。"""
    data = torch.randn(n_pool, cfg.n_tokens, cfg.token_dim) * 0.7
    text = torch.randn(n_pool, cfg.text_len, cfg.text_dim) * 0.5
    # 概念标签与数据相关（可学习），用于验证 g_c 的辅助损失能下降
    c = (data[:, :, :cfg.n_concepts].mean(dim=1) > 0).float()
    return data.to(device), text.to(device), c.to(device)


def run_arm(arm: str, cfg: ArmConfig, data, text, concepts, steps: int, batch: int, lr: float, device):
    print(f"\n===== arm = {arm} =====")
    model = build_arm(arm, cfg).to(device)
    n_par = count_params(model)
    print(f"params = {n_par/1e6:.2f}M   (width={cfg.width} depth={cfg.depth} "
          f"tokens={cfg.n_tokens} token_dim={cfg.token_dim})")

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0,
                            fused=(device.type == "cuda"))
    n_pool = data.shape[0]

    # ---- init 检查：adaLN-Zero 初始化下速度应接近 0 ----
    with torch.no_grad():
        idx = torch.randint(0, n_pool, (batch,), device=device)
        z = torch.randn(batch, cfg.n_tokens, cfg.token_dim, device=device)
        tt = torch.rand(batch, device=device) * 0.9 + 0.05
        v0 = model(z, tt, text[idx])
        max0 = float(v0.abs().max())
    print(f"  adaLN-Zero init |v|max = {max0:.2e}  ({'OK' if max0 < 1e-2 else 'WARN'})")

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    log = {}
    t0 = time.time()
    loss_val = float("nan")
    grad_ok = True
    for step in range(1, steps + 1):
        idx = torch.randint(0, n_pool, (batch,), device=device)
        z1 = data[idx]
        z0 = torch.randn_like(z1)
        t = torch.sigmoid(torch.randn(batch, device=device) * 1.0).clamp(1e-3, 1 - 1e-3)
        tt = t[:, None, None]
        zt = (1 - tt) * z0 + tt * z1
        target = z1 - z0
        txt = text[idx]

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            if arm == "pi":
                v, aux = model(zt, t, txt, return_aux=True)
                g = aux["g"]
            else:
                v = model(zt, t, txt)
        # 损失在 autocast 之外算（BCE 不兼容 autocast）
        loss = F.mse_loss(v.float(), target)
        if arm == "pi":
            loss = loss + 0.1 * F.binary_cross_entropy(g.float().clamp(1e-6, 1 - 1e-6), concepts[idx])

        assert v.shape == z1.shape, f"shape mismatch {tuple(v.shape)} vs {tuple(z1.shape)}"

        opt.zero_grad(set_to_none=True)
        loss.backward()
        gnorm = sum((p.grad.norm() ** 2 for p in model.parameters() if p.grad is not None)) ** 0.5
        grad_ok &= bool(gnorm > 0)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        loss_val = float(loss.detach())
        if step in (1, 20, 50, 100, 150, 200) or step == steps:
            log[step] = loss_val
            print(f"  step {step:4d}  loss {loss_val:.4f}  |g|={float(gnorm):.2f}  "
                  f"{(time.time()-t0):.1f}s")

    dt = time.time() - t0
    peak = torch.cuda.max_memory_allocated() / 1e6 if device.type == "cuda" else 0.0
    finite_ok = _finite(v) and all(map(lambda x: x == x, log.values()))
    first = log.get(1, float("nan")); last = log.get(steps, float("nan"))
    dropped = last < first * 0.98 if (first == first and last == last) else False
    print(f"  --> params {n_par/1e6:.2f}M | {steps} steps in {dt:.1f}s "
          f"({steps/dt:.2f} it/s) | peak {peak:.0f} MB | loss {first:.3f}->{last:.3f} "
          f"({'↓ good' if dropped else 'flat'}) | finite={finite_ok} grad_ok={grad_ok}")
    ok = finite_ok and grad_ok and (dropped or steps < 50)
    return {"arm": arm, "params": n_par, "ok": ok, "loss_first": first, "loss_last": last,
            "peak_mb": peak, "sec": dt}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default="all", choices=["all", "dit", "mmdit", "pi"])
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n_pool", type=int, default=64)
    # 冒烟用小配置；真实训练用 width=384 depth=12（见 docs/07 §2）
    ap.add_argument("--width", type=int, default=256)
    ap.add_argument("--depth", type=int, default=6)
    args = ap.parse_args()

    set_seed(args.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device = {dev}  torch={torch.__version__}")
    if dev.type == "cuda":
        print(f"gpu = {torch.cuda.get_device_name(0)}  cap={torch.cuda.get_device_capability(0)}")

    cfg = ArmConfig(width=args.width, depth=args.depth)
    data, text, concepts = make_synthetic(cfg, args.n_pool, dev)

    arms = ["dit", "mmdit", "pi"] if args.arm == "all" else [args.arm]
    results = [run_arm(a, cfg, data, text, concepts, args.steps, args.batch, args.lr, dev) for a in arms]

    print("\n========== SUMMARY ==========")
    for r in results:
        print(f"  {r['arm']:5s}  params={r['params']/1e6:5.2f}M  "
              f"loss {r['loss_first']:.3f}->{r['loss_last']:.3f}  "
              f"{r['sec']:.1f}s  peak {r['peak_mb']:.0f}MB  {'PASS' if r['ok'] else 'FAIL'}")
    all_ok = all(r["ok"] for r in results)
    print("\nRESULT:", "ALL PASS" if all_ok else "SOME FAILED")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
