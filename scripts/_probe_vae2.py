import os, glob, math
import torch
from PIL import Image
import torchvision.transforms as T
from diffusers import AutoencoderKL

torch.manual_seed(0)
dev = "cuda" if torch.cuda.is_available() else "cpu"

# ---- build VAE from local config + weights ----
cfg = dict(
    _class_name="AutoencoderKL", in_channels=3, out_channels=3,
    down_block_types=["DownEncoderBlock2D"] * 4,
    up_block_types=["UpDecoderBlock2D"] * 4,
    block_out_channels=[128, 256, 512, 512], layers_per_block=2,
    latent_channels=4, norm_num_groups=32, sample_size=512,
    scaling_factor=0.18215,
)
vae = AutoencoderKL(**{k: v for k, v in cfg.items() if k != "_class_name"}).to(dev).eval()
import safetensors.torch as st
p = r"D:\ComfyUI-aki-v1.4\ComfyUI-aki-v1.4\models\vae\vae-ft-mse-840000-ema-pruned.safetensors"
missing, unexpected = vae.load_state_dict(st.load_file(p), strict=False)
print("VAE loaded. missing=", len(missing), "unexpected=", len(unexpected))
sf = 0.18215

# ---- a real image ----
d = r"D:\图片\古风"
imgs = []
for root, _, files in os.walk(d):
    for f in files:
        if f.lower().endswith((".jpg", ".jpeg", ".png", ".webp")):
            imgs.append(os.path.join(root, f))
print("style images:", len(imgs), "first:", os.path.basename(imgs[0]))
tf = T.Compose([T.Lambda(lambda im: im.convert("RGB")),
                T.CenterCrop(min(Image.open(imgs[0]).size)),
                T.Resize((256, 256)),
                T.ToTensor()])
x = tf(Image.open(imgs[0]))[None].to(dev) * 2 - 1  # [-1,1]
with torch.no_grad():
    z = vae.encode(x).latent_dist.mode() * sf
    rec = vae.decode(z / sf).sample.clamp(-1, 1)
mse = torch.mean((rec - x) ** 2).item()
psnr = 10 * math.log10(4.0 / max(mse, 1e-8))  # range 2 -> 2^2=4
print("latent", tuple(z.shape), "PSNR", round(psnr, 2))
os.makedirs(r"D:\Pi\runs\real", exist_ok=True)
a = ((x[0].clamp(-1, 1) + 1) / 2).cpu(); b = ((rec[0] + 1) / 2).cpu()
grid = torch.cat([a, b], dim=2)
T.ToPILImage()(grid).save(r"D:\Pi\runs\real\_vae_roundtrip.png")
print("saved roundtrip png")

# ---- pi backbone quick fwd under this torch ----
import sys; sys.path.insert(0, r"D:\Pi")
from pi.models.arms_v2 import ArmConfig, build_arm
acfg = ArmConfig(width=256, depth=6)
m = build_arm("pi", acfg).to(dev)
x2 = torch.randn(4, acfg.n_tokens, acfg.token_dim, device=dev)
t = torch.rand(4, device=dev)
te = torch.zeros(4, 1, acfg.text_dim, device=dev)
v = m(x2, t, te)
print("pi fwd under torch", torch.__version__, "->", tuple(v.shape), "finite", bool(torch.isfinite(v).all()))
