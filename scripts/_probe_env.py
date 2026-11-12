import os
import torch
import diffusers
from PIL import Image

print("python torch", torch.__version__, "cuda", torch.cuda.is_available())
print("diffusers", diffusers.__version__)

cands = [r"D:\图片\古风", r"D:\图片\niji", r"D:\图片\MJ1024", r"D:\图片\旅行"]
for d in cands:
    imgs = []
    for root, _, files in os.walk(d):
        for f in files:
            if f.lower().endswith((".jpg", ".jpeg", ".png", ".webp")):
                imgs.append(os.path.join(root, f))
    sz = ""
    if imgs:
        try:
            sz = str(Image.open(imgs[0]).size)
        except Exception as e:
            sz = "err"
    print(f"{d}: recursive_images={len(imgs)}  sample_size={sz}")

p = r"D:\ComfyUI-aki-v1.4\ComfyUI-aki-v1.4\models\vae\vae-ft-mse-840000-ema-pruned.safetensors"
print("VAE path exists:", os.path.exists(p))
try:
    from diffusers import AutoencoderKL
    vae = AutoencoderKL.from_single_file(p)
    n = sum(x.numel() for x in vae.parameters()) / 1e6
    print("VAE from_single_file OK:", type(vae).__name__, f"{n:.1f}M params")
except Exception as e:
    print("VAE load FAIL:", repr(e)[:400])
