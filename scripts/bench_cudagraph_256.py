"""M1 待办：256-token 采样 CUDA Graph「单步捕获 × 重放」测速。

背景（docs/75 §6.3 第4条 / §11）：
- 32-token 采样已实测 CUDA Graph 全环捕获 3.69×；
- 256-token 因计算受限、8GB 显存下 30 步全环捕获 OOM，建议改「单步图 × 重放」，
  但收益待实测。本脚本就是补这一项：捕获**单步**去噪（固定 shape + 静态缓冲区），
  采样时逐步 copy 输入 t、replay 单步图，对比 eager 逐帧前向。

只测裸速度（随机权重/随机文本），不依赖数据/ckpt。输出一行 JSON/组。
用法：
  python scripts/bench_cudagraph_256.py --preset M --n-tokens 256 --token-dim 16 --steps 30 --dtype bf16
"""
import argparse
import contextlib
import json
import time

import torch

from pi.models.arms_v2 import ArmConfig, PiV2Backbone

PRESETS = {"S": (256, 8, 4), "M": (384, 12, 6), "L": (512, 24, 8)}


def build_model(w, d, h, nt, td, device):
    cfg = ArmConfig(n_tokens=nt, token_dim=td, text_dim=768, text_len=77,
                    width=w, depth=d, heads=h, rank=8, n_concepts=8, pi_v2_mode="cross")
    return PiV2Backbone(cfg).to(device)


def autocast_ctx(dtype, device):
    if dtype == "bf16" and device.type == "cuda":
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


@torch.no_grad()
def eager_sample(model, z0, emb, mask, steps, dtype, device):
    z = z0.clone()
    dt = 1.0 / steps
    with autocast_ctx(dtype, device):
        for s in range(steps):
            t = torch.full((z.shape[0],), s * dt, device=device)
            v = model(z, t, emb, mask)
            z = z + v.float() * dt
    return z


@torch.no_grad()
def build_graph(model, z0, emb, mask, steps, dtype, device):
    """捕获单步去噪图：static_z <- static_z + v(static_z,static_t,emb)*dt。"""
    static_z = z0.clone()
    static_t = torch.zeros(z0.shape[0], device=device)
    static_emb = emb.clone()
    static_mask = mask.clone()
    dt = 1.0 / steps

    def step():
        with autocast_ctx(dtype, device):
            v = model(static_z, static_t, static_emb, static_mask)
            static_z.add_(v.float(), alpha=dt)

    # 侧流 warmup（CUDA Graph 官方推荐流程）
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            step()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        step()
    torch.cuda.synchronize()

    def run():
        static_z.copy_(z0)               # 每次采样重置初始 latent（图外普通拷贝）
        for k in range(steps):
            static_t.fill_(k * dt)       # 更新静态输入 t
            g.replay()
        return static_z

    return run


def timeit(fn, iters, device):
    fn()  # warm
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(iters):
        fn()
    if device.type == "cuda":
        torch.cuda.synchronize()
    return (time.time() - t0) / iters


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="M", choices=list(PRESETS))
    ap.add_argument("--n-tokens", type=int, default=256)
    ap.add_argument("--token-dim", type=int, default=16)
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--dtype", default="bf16", choices=["bf16", "fp32"])
    ap.add_argument("--batches", type=int, nargs="+", default=[1, 8])
    ap.add_argument("--iters", type=int, default=5)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    device = torch.device(args.device)
    w, d, h = PRESETS[args.preset]
    model = build_model(w, d, h, args.n_tokens, args.token_dim, device).eval()
    nparam = sum(p.numel() for p in model.parameters())

    results = []
    for B in args.batches:
        z0 = torch.randn(B, args.n_tokens, args.token_dim, device=device)
        emb = torch.randn(B, 77, 768, device=device)
        mask = torch.ones(B, 77, dtype=torch.bool, device=device)

        row = {"batch": B}
        # eager
        try:
            oe = eager_sample(model, z0, emb, mask, args.steps, args.dtype, device)
            dt_e = timeit(lambda: eager_sample(model, z0, emb, mask, args.steps, args.dtype, device),
                          args.iters, device)
            row["eager_s_total"] = round(dt_e, 4)
            row["eager_s_per_img"] = round(dt_e / B, 5)
            row["eager_ms_per_step"] = round(dt_e / args.steps * 1e3, 2)
        except Exception as e:
            row["eager_err"] = f"{type(e).__name__}: {e}"
            oe = None
        # graph 单步重放
        try:
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            run = build_graph(model, z0, emb, mask, args.steps, args.dtype, device)
            og = run()
            maxdiff = float((og - oe).abs().max()) if oe is not None else None
            dt_g = timeit(run, args.iters, device)
            row["graph_s_total"] = round(dt_g, 4)
            row["graph_s_per_img"] = round(dt_g / B, 5)
            row["graph_ms_per_step"] = round(dt_g / args.steps * 1e3, 2)
            row["graph_maxdiff_vs_eager"] = maxdiff
            if oe is not None and dt_g > 0:
                row["speedup"] = round(dt_e / dt_g, 3)
        except Exception as e:
            row["graph_err"] = f"{type(e).__name__}: {e}"
            torch.cuda.empty_cache()
        results.append(row)
        print(json.dumps(row, ensure_ascii=False))

    print(json.dumps({"meta": {"preset": args.preset, "params_M": round(nparam / 1e6, 2),
                               "n_tokens": args.n_tokens, "token_dim": args.token_dim,
                               "dtype": args.dtype, "steps": args.steps},
                      "rows": results}, ensure_ascii=False))


if __name__ == "__main__":
    main()
