import sys, torch
sys.path.insert(0, r"D:\Pi")
from pi.models.ae_registry import build_ae

x = torch.rand(2, 3, 64, 64)
for kind, cfg in [
    ("wide32", dict(image_size=64, in_ch=3, latent_ch=20, width=96, grid_h=4, grid_w=8)),
    ("tvae", dict(image_size=64, in_ch=3, latent_ch=10, width=64, grid_h=8, grid_w=8)),
]:
    m = build_ae(kind, cfg)
    n = sum(p.numel() for p in m.parameters()) / 1e6
    if kind == "tvae":
        rec, mu, lv = m(x)
        assert rec.shape == (2, 3, 64, 64), rec.shape
        assert mu.shape == (2, 64, 10), mu.shape
        loss = rec.mean() + mu.mean() + lv.mean()
    else:
        rec = m(x)
        assert rec.shape == (2, 3, 64, 64), rec.shape
        assert m.encode(x).shape == (2, 32, 20), m.encode(x).shape
        loss = rec.mean()
    loss.backward()
    grad_ok = any(p.grad is not None for p in m.parameters())
    print(f"{kind}: params={n:.2f}M rec={tuple(rec.shape)} loss_ok grad={grad_ok} n_tokens={m.n_tokens}")
print("OK sanity")
