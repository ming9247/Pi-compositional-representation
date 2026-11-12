import sys, torch
sys.path.insert(0, r"D:\Pi")
from pi.models.patch_ae import PatchAE, PatchAEConfig

# 1) 旧 8x8 ckpt 必须严格加载
ck = torch.load(r"D:\Pi\runs\tokenizer_patch_mo2\patch_ae.pt", map_location="cpu", weights_only=False)
cfg = PatchAEConfig(**ck["cfg"])
m = PatchAE(cfg)
missing = m.load_state_dict(ck["model"], strict=True)
print("old 8x8 load OK, grid=", (m.gh, m.gw), "n_tokens=", m.n_tokens, "latent_ch=", cfg.latent_ch)
x = torch.rand(2, 3, 64, 64)
z = m.encode(x); r = m.decode(z)
print("  8x8 encode", tuple(z.shape), "decode", tuple(r.shape))

# 2) 新 4x8 latent20 形状
cfg2 = PatchAEConfig(latent_ch=20, width=64, grid_h=4, grid_w=8)
m2 = PatchAE(cfg2)
z2 = m2.encode(x); r2 = m2.decode(z2)
print("new 4x8 encode", tuple(z2.shape), "decode", tuple(r2.shape), "n_tokens=", m2.n_tokens,
      "params=", round(sum(p.numel() for p in m2.parameters())/1e6, 3), "M")
print("OK")
