import os, math, json
import torch
from PIL import Image
import torchvision.transforms as T
from diffusers import AutoencoderKL

torch.manual_seed(0)
dev = "cuda" if torch.cuda.is_available() else "cpu"
p = r"D:\ComfyUI-aki-v1.4\ComfyUI-aki-v1.4\models\vae\vae-ft-mse-840000-ema-pruned.safetensors"

cfg = dict(_class_name="AutoencoderKL", in_channels=3, out_channels=3,
           down_block_types=["DownEncoderBlock2D"] * 4,
           up_block_types=["UpDecoderBlock2D"] * 4,
           block_out_channels=[128, 256, 512, 512], layers_per_block=2,
           latent_channels=4, norm_num_groups=32, sample_size=512,
           scaling_factor=0.18215)
os.makedirs(r"D:\Pi\configs", exist_ok=True)
cfg_path = r"D:\Pi\configs\vae_sd15.json"
with open(cfg_path, "w", encoding="utf-8") as f:
    json.dump(cfg, f, ensure_ascii=False, indent=2)

vae = None
for desc, kw in [("config=dict", dict(config=cfg)),
                 ("config=path", dict(config=cfg_path)),
                 ("original_config=path", dict(original_config=cfg_path))]:
    try:
        vae = AutoencoderKL.from_single_file(p, **kw)
        print("LOADED via", desc)
        break
    except Exception as e:
        print("fail", desc, "->", repr(e)[:160])

assert vae is not None
vae = vae.to(dev).eval()
print("vae scaling_factor", getattr(vae.config, "scaling_factor", None),
      "latent_channels", vae.config.latent_channels)
sf = vae.config.scaling_factor

d = r"D:\图片\古风"
imgs = [os.path.join(root, f) for root, _, fs in os.walk(d)
        for f in fs if f.lower().endswith((".jpg", ".jpeg", ".png", ".webp"))]
im0 = Image.open(imgs[0])
tf = T.Compose([T.Lambda(lambda im: im.convert("RGB")),
                T.CenterCrop(min(im0.size)), T.Resize((256, 256)), T.ToTensor()])
x = tf(im0)[None].to(dev) * 2 - 1
with torch.no_grad():
    z = vae.encode(x).latent_dist.mode() * sf
    rec = vae.decode(z / sf).sample.clamp(-1, 1)
mse = torch.mean((rec - x) ** 2).item()
print("latent", tuple(z.shape), "PSNR", round(10 * math.log10(4.0 / max(mse, 1e-8)), 2))
a = ((x[0].clamp(-1, 1) + 1) / 2).cpu(); b = ((rec[0] + 1) / 2).cpu()
T.ToPILImage()(torch.cat([a, b], dim=2)).save(r"D:\Pi\runs\real\_vae_roundtrip.png")
print("saved roundtrip")
