"""最佳可用采样：无条件(text=0)、cfg=1.0、50步、n=16。"""
import os, sys, math, gc
import torch
from PIL import Image
sys.path.insert(0, "/home/RakSol/pi")
from pi.models.arms_v2 import ArmConfig, build_arm
from pi.models.latent_patch import unpatchify
from pi.models.vae_io import load_sd_vae

dev = "cuda"
ck = torch.load("/home/RakSol/pi/runs/pi_full/model.pt", map_location="cpu", weights_only=False)
cfg = ArmConfig(**ck["cfg"]); man = ck["data_manifest"]
outdir = "/home/RakSol/pi/runs/pi_full/best"; os.makedirs(outdir, exist_ok=True)
model = build_arm("pi", cfg).to(dev).eval(); model.load_state_dict(ck["model"])
vae, sf = load_sd_vae(dev)
cmean = torch.tensor(man["latent_channel_mean"]).view(1,4,1,1).to(dev)
cstd = torch.tensor(man["latent_channel_std"]).view(1,4,1,1).to(dev)

@torch.no_grad()
def gen(n, steps):
    z = torch.randn(n, cfg.n_tokens, cfg.token_dim, device=dev)
    txt = torch.zeros(n, cfg.text_len, cfg.text_dim, device=dev)
    for i in range(steps):
        t = torch.full((n,), i/steps, device=dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            v = model(z, t, txt)
        z = z + v.float()/steps
    lat = unpatchify(z)
    imgs = vae.decode(((lat*cstd+cmean)/sf)).sample.clamp(-1,1)
    return ((imgs+1)/2).clamp(0,1).cpu()

def save_grid(imgs, path, cols=4):
    n = imgs.shape[0]; rows = math.ceil(n/cols); H,W = imgs.shape[2],imgs.shape[3]
    g = Image.new("RGB",(cols*W, rows*H))
    for i in range(n):
        im = Image.fromarray((imgs[i].permute(1,2,0).numpy()*255).astype("uint8"))
        g.paste(im, ((i%cols)*W, (i//cols)*H))
    g.save(path); print("saved", path, g.size, flush=True)

torch.manual_seed(0)
save_grid(gen(16, 50), os.path.join(outdir, "grid_best.png"))
print("DONE best")
