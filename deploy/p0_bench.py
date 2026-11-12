"""P0 吞吐/显存基准：π 模型 前向+反向+优化器，合成数据，warmup 后计时。
打印 RESULT 行，便于脚本解析。支持 eager / torch.compile。
"""
import os, sys, time, argparse, traceback
import torch
sys.path.insert(0, "/home/XIpRb2/pi")
sys.path.insert(0, os.path.expanduser("~/pi"))
from pi.models.arms_v2 import ArmConfig, build_arm, count_params

ap = argparse.ArgumentParser()
ap.add_argument("--batch", type=int, default=32)
ap.add_argument("--compile", type=int, default=0)
ap.add_argument("--steps", type=int, default=60)
ap.add_argument("--warmup", type=int, default=15)
ap.add_argument("--width", type=int, default=544)
ap.add_argument("--depth", type=int, default=10)
ap.add_argument("--heads", type=int, default=6)
ap.add_argument("--n_tokens", type=int, default=64)
ap.add_argument("--token_dim", type=int, default=64)
ap.add_argument("--text_dim", type=int, default=768)
ap.add_argument("--text_len", type=int, default=16)
ap.add_argument("--tag", default="")
args = ap.parse_args()

dev = "cuda"
torch.set_float32_matmul_precision("high")
cfg = ArmConfig(n_tokens=args.n_tokens, token_dim=args.token_dim, text_dim=args.text_dim,
                text_len=args.text_len, width=args.width, depth=args.depth, heads=args.heads,
                n_concepts=8)
model = build_arm("pi", cfg).to(dev)
fwd = torch.compile(model) if args.compile else model
opt = torch.optim.AdamW(model.parameters(), lr=1e-4, fused=True)

N = 2048
Tok = torch.randn(N, args.n_tokens, args.token_dim, device=dev)
B = args.batch

def one():
    idx = torch.randint(0, N, (B,), device=dev)
    z1 = Tok[idx]; z0 = torch.randn_like(z1)
    t = torch.rand(B, device=dev).clamp(1e-3, 1 - 1e-3); tt = t[:, None, None]
    zt = (1 - tt) * z0 + tt * z1
    txt = torch.zeros(B, args.text_len, args.text_dim, device=dev)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        v = fwd(zt, t, txt)
    loss = (v.float() - (z1 - z0)).pow(2).mean()
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    return loss

try:
    t0 = time.time()
    for _ in range(args.warmup):
        one()
    torch.cuda.synchronize()
    warm_t = time.time() - t0
    t0 = time.time()
    for _ in range(args.steps):
        one()
    torch.cuda.synchronize()
    run_t = time.time() - t0
    it_s = args.steps / run_t
    mem = torch.cuda.max_memory_allocated() / 1e9
    print(f"RESULT tag={args.tag} batch={B} compile={args.compile} "
          f"it_s={it_s:.2f} ms_per_step={run_t/args.steps*1000:.1f} warm_s={warm_t:.1f} "
          f"peak_mem_GB={mem:.2f} params={count_params(model)/1e6:.1f}M", flush=True)
except Exception:
    print(f"RESULT tag={args.tag} batch={B} compile={args.compile} FAILED", flush=True)
    traceback.print_exc()
