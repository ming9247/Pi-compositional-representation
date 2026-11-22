"""π 完整版架构速度基线/对照工具（M1）。

只测模型前向/反向与采样循环的裸速度，不依赖任何数据/ckpt；用于建立
"训练吞吐(样本/s)" 与 "出图 s/img" 的基线和优化前后对照。

注意：本机 Windows + torch 2.8 无可用 Triton，torch.compile 不可用（已验证），
因此 --compile 仅作探测，失败会回退到未编译模型继续测量。

用法：
  python scripts/bench_pi_speed.py --preset S --dtype fp32
  python scripts/bench_pi_speed.py --preset M --n-tokens 256 --token-dim 16 --dtype bf16
输出：一行 JSON。
"""
import argparse, json, time, contextlib, torch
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


def bench_train(model, B, nt, td, iters, warmup, dtype, device):
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    model.train()
    x = torch.randn(B, nt, td, device=device)
    te = torch.randn(B, 77, 768, device=device)
    tm = torch.ones(B, 77, dtype=torch.bool, device=device)
    t = torch.rand(B, device=device)

    def step():
        with autocast_ctx(dtype, device):
            v = model(x, t, te, tm)
            loss = v.float().pow(2).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

    for _ in range(warmup):
        step()
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(iters):
        step()
    if device.type == "cuda":
        torch.cuda.synchronize()
    dt = time.time() - t0
    return iters / dt, dt / iters, B * iters / dt


@torch.no_grad()
def bench_sample(model, B, nt, td, steps, dtype, device):
    model.eval()
    te = torch.randn(B, 77, 768, device=device)
    tm = torch.ones(B, 77, dtype=torch.bool, device=device)
    x = torch.randn(B, nt, td, device=device)
    dt_step = 1.0 / steps

    def run():
        z = x.clone()
        with autocast_ctx(dtype, device):
            for s in range(steps):
                tt = torch.full((B,), s * dt_step, device=device)
                v = model(z, tt, te, tm)
                z = z + v.float() * dt_step
        return z

    run()
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.time()
    run()
    if device.type == "cuda":
        torch.cuda.synchronize()
    dt = time.time() - t0
    return dt, dt / B


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="S", choices=list(PRESETS))
    ap.add_argument("--n-tokens", type=int, default=32)
    ap.add_argument("--token-dim", type=int, default=20)
    ap.add_argument("--dtype", default="fp32", choices=["bf16", "fp32"])
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--sample-steps", type=int, default=30)
    ap.add_argument("--sample-batch", type=int, default=1)
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    device = torch.device(args.device)
    w, d, h = PRESETS[args.preset]
    model = build_model(w, d, h, args.n_tokens, args.token_dim, device)
    nparam = sum(p.numel() for p in model.parameters())

    used_compile = False
    if args.compile:
        try:
            model = torch.compile(model)
            used_compile = True
        except Exception as e:
            print("# compile unavailable:", type(e).__name__)

    its, s_it, thr = bench_train(model, args.batch, args.n_tokens, args.token_dim,
                                 args.iters, args.warmup, args.dtype, device)
    samp_dt, samp_s_img = bench_sample(model, args.sample_batch, args.n_tokens, args.token_dim,
                                       args.sample_steps, args.dtype, device)

    out = {
        "preset": args.preset, "width": w, "depth": d, "heads": h,
        "n_tokens": args.n_tokens, "token_dim": args.token_dim, "params_M": round(nparam / 1e6, 2),
        "dtype": args.dtype, "compile": used_compile, "device": str(device),
        "train_batch": args.batch, "train_it_per_s": round(its, 3),
        "train_ms_per_it": round(s_it * 1e3, 1), "train_samples_per_s": round(thr, 1),
        "sample_steps": args.sample_steps, "sample_batch": args.sample_batch,
        "sample_s_per_image": round(samp_s_img, 4), "sample_s_total_batch": round(samp_dt, 3),
    }
    print(json.dumps(out, ensure_ascii=False))


if __name__ == "__main__":
    main()
