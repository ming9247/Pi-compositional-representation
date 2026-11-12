"""4060 基准：P0 的 pi-60M 配置(w544,d10,tl16) vs ~150M，测 it/s 比例，供 5090 预算外推。"""
import sys, time, gc
sys.path.insert(0, r"D:\Pi")
import torch
from pi.models.arms_v2 import ArmConfig, build_arm, count_params

dev = "cuda"
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.benchmark = True

def cfg(w, d, tl=16, h=6):
    return ArmConfig(n_tokens=64, token_dim=64, text_dim=768, text_len=tl,
                     width=w, depth=d, heads=h, n_concepts=8)

def bench(arm, c, bs):
    gc.collect(); torch.cuda.empty_cache()
    m = build_arm(arm, c).to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-4, fused=True)
    N = 2048
    Tok = torch.randn(N, c.n_tokens, c.token_dim, device=dev)
    def one():
        idx = torch.randint(0, N, (bs,), device=dev)
        z1 = Tok[idx]; z0 = torch.randn_like(z1)
        t = torch.rand(bs, device=dev).clamp(1e-3, 1-1e-3); tt = t[:, None, None]
        zt = (1-tt)*z0 + tt*z1
        txt = torch.zeros(bs, c.text_len, c.text_dim, device=dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            v = m(zt, t, txt)
        loss = (v.float() - (z1 - z0)).pow(2).mean()
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
    for _ in range(5): one()
    torch.cuda.synchronize(); t0 = time.time(); it = 15
    for _ in range(it): one()
    torch.cuda.synchronize(); dt = (time.time()-t0)/it
    n = count_params(m)/1e6
    del m, opt, Tok; gc.collect(); torch.cuda.empty_cache()
    return n, bs/dt, dt*1000

print("=== 4060 it/s  (bs32, tl16) ===")
rows = [("pi", cfg(544,10), "P0-60M"), ("pi", cfg(768,12), "150M"),
        ("dit", cfg(544,10), "P0-60M"), ("dit", cfg(720,12), "150M"),
        ("mmdit", cfg(544,10), "P0-60M"), ("mmdit", cfg(800,12), "150M")]
res = {}
for arm, c, tag in rows:
    for bs in (32, 16):
        try:
            n, ips, ms = bench(arm, c, bs)
            print(f"{arm:5s} {tag:7s} bs={bs:3d} params={n:6.1f}M  {ips:6.1f} it/s  {ms:5.0f} ms")
            res[(arm,tag)] = ips
            break
        except RuntimeError as e:
            if "out of memory" in str(e).lower(): print(f"{arm} {tag} bs{bs} OOM"); gc.collect(); torch.cuda.empty_cache()
            else: raise
print("\n=== ratio it/s(60M)/it/s(150M) per arm ===")
for arm in ("pi","dit","mmdit"):
    a=res.get((arm,"P0-60M")); b=res.get((arm,"150M"))
    if a and b: print(f"{arm}: {a:.1f}/{b:.1f} = {a/b:.2f}x slowdown")
