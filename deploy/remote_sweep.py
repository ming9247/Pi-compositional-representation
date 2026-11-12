"""采样配置扫描：同一训练权重，扫 CFG，用带文本(CAPTION)的 CFG 采样，选出合适配置。"""
import os, sys, math
import torch
from PIL import Image
sys.path.insert(0, "/home/RakSol/pi")
from pi.models.arms_v2 import ArmConfig, build_arm
from pi.models.latent_patch import unpatchify
from pi.models.vae_io import load_sd_vae
from pi.models.text_encoder_clip import FrozenCLIPText

dev = "cuda"
ck = torch.load("/home/RakSol/pi/runs/pi_full/model.pt", map_location="cpu", weights_only=False)
cfg = ArmConfig(**ck["cfg"]); man = ck["data_manifest"]
outdir = "/home/RakSol/pi/runs/pi_full/sweep"; os.makedirs(outdir, exist_ok=True)
model = build_arm("pi", cfg).to(dev).eval(); model.load_state_dict(ck["model"])
vae, sf = load_sd_vae(dev)
cmean = torch.tensor(man["latent_channel_mean"]).view(1,4,1,1).to(dev)
cstd = torch.tensor(man["latent_channel_std"]).view(1,4,1,1).to(dev)
cliper = FrozenCLIPText(model_name="openai/clip-vit-large-patch14", device=dev)
CAP = "一个白衣古风女子，站在桃花树下，柔和光线，高细节"

@torch.no_grad()
def gen(n, steps, cfg_scale, use_text=True):
    z = torch.randn(n, cfg.n_tokens, cfg.token_dim, device=dev)
    if use_text:
        tc, _, mc = cliper.encode([CAP]*n); tu, _, mu = cliper.encode([""]*n)
    for i in range(steps):
        t = torch.full((n,), i/steps, device=dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            if use_text and cfg_scale > 1.0:
                z2 = torch.cat([z, z], 0); t2 = torch.cat([t, t], 0)
                tx = torch.cat([tc, tu], 0); mk = torch.cat([mc, mu], 0)
                vv = model(z2, t2, tx, text_mask=mk); vc, vu = vv.chunk(2, 0)
                v = vu + cfg_scale*(vc-vu)
            elif use_text:
                v = model(z, t, tc, text_mask=mc)
            else:
                v = model(z, t, torch.zeros(n, cfg.text_len, cfg.text_dim, device=dev))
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

torch.manual_seed(1)
for cs in [1.0, 1.3, 1.6, 2.0]:
    save_grid(gen(8, 50, cs), os.path.join(outdir, f"cfg{cs}.png"))
# 步数对比（cfg=1.3）
for st in [25, 50, 100]:
    save_grid(gen(8, st, 1.3), os.path.join(outdir, f"steps{st}.png"))
print("DONE sweep")
