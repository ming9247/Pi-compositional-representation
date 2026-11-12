"""诊断采样：用已训练权重，对比 (a) 原样 cfg=1 / (b) 强制小几何偏置 + 大 sigma，看结构是否恢复。"""
import os, sys, math, json
import torch
from PIL import Image
sys.path.insert(0, "/home/RakSol/pi")
from pi.models.arms_v2 import ArmConfig, build_arm
from pi.models.latent_patch import unpatchify
from pi.models.vae_io import load_sd_vae

dev = "cuda"
ck = torch.load("/home/RakSol/pi/runs/pi_full/model.pt", map_location="cpu", weights_only=False)
cfg = ArmConfig(**ck["cfg"]); man = ck["data_manifest"]
outdir = "/home/RakSol/pi/runs/pi_full/diag"; os.makedirs(outdir, exist_ok=True)
vae, sf = load_sd_vae(dev)
cmean = torch.tensor(man["latent_channel_mean"]).view(1,4,1,1).to(dev)
cstd = torch.tensor(man["latent_channel_std"]).view(1,4,1,1).to(dev)

@torch.no_grad()
def gen(model, n=8, steps=50, cfg_scale=1.0):
    z = torch.randn(n, cfg.n_tokens, cfg.token_dim, device=dev)
    for i in range(steps):
        t = torch.full((n,), i/steps, device=dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            v = model(z, t, torch.zeros(n, cfg.text_len, cfg.text_dim, device=dev))
        z = z + v.float()/steps
    lat = unpatchify(z)
    with torch.no_grad():
        imgs = vae.decode(((lat*cstd+cmean)/sf)).sample.clamp(-1,1)
    imgs = ((imgs+1)/2).clamp(0,1).cpu()
    return imgs

def save_grid(imgs, path, cols=4):
    n = imgs.shape[0]; rows = math.ceil(n/cols); H,W = imgs.shape[2],imgs.shape[3]
    g = Image.new("RGB",(cols*W, rows*H))
    for i in range(n):
        im = Image.fromarray((imgs[i].permute(1,2,0).numpy()*255).astype("uint8"))
        g.paste(im, ((i%cols)*W, (i//cols)*H))
    g.save(path); print("saved", path, g.size)

def build():
    m = build_arm("pi", cfg).to(dev).eval(); m.load_state_dict(ck["model"]); return m

torch.manual_seed(0)
# (a) as-is
m = build(); save_grid(gen(m), os.path.join(outdir,"asis.png"))
# (b) force small bias + sigma=1
m = build()
with torch.no_grad():
    m.bias_scale.data = torch.tensor(0.05, device=dev)
    m.log_sigma.data = torch.full_like(m.log_sigma.data, math.log(1.0))
save_grid(gen(m), os.path.join(outdir,"nobias.png"))
# (c) bias scale 0 (完全去掉)
m = build()
with torch.no_grad(): m.bias_scale.data = torch.tensor(0.0, device=dev)
save_grid(gen(m), os.path.join(outdir,"bias0.png"))
print("DONE diag")
