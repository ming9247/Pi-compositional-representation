"""真实 val 内部的 CMMD 下限（split-half），用于解释生成 CMMD 的绝对量级。"""
import json, sys
import numpy as np
import torch
from PIL import Image
sys.path.insert(0, r"D:\Pi")
sys.path.insert(0, r"D:\Pi\scripts")
from pi.models.vae_io import load_sd_vae
from eval_protocol_v2 import clip_image_feats, rbf_mmd

D = r"D:\Pi\runs\real\guofeng1529"
man = json.load(open(D + r"\manifest.json", encoding="utf-8"))
L = torch.from_numpy(np.load(D + r"\latents.npy")).float()
sp = json.load(open(D + r"\split_v2.json", encoding="utf-8"))
idx = sp["val"]
dev = torch.device("cuda")
cmean = torch.tensor(man["latent_channel_mean"]).view(1, 4, 1, 1).to(dev)
cstd = torch.tensor(man["latent_channel_std"]).view(1, 4, 1, 1).to(dev)
sf = float(man["scaling_factor"])
vae, _ = load_sd_vae(str(dev))
imgs = []
for i in range(0, len(idx), 8):
    out = vae.decode(((L[idx[i:i + 8]].to(dev) * cstd + cmean) / sf)).sample.clamp(-1, 1)
    out = ((out + 1) / 2).clamp(0, 1).mul(255).byte().permute(0, 2, 3, 1).cpu().numpy()
    imgs += [Image.fromarray(x) for x in out]
del vae
from transformers import CLIPModel
clip = CLIPModel.from_pretrained(r"D:\Pi\.cache\clip-vit-large-patch14").to(dev).eval()
f = torch.nn.functional.normalize(clip_image_feats(clip, imgs, dev).float(), dim=-1)
rng = np.random.default_rng(0)
vals = []
for _ in range(30):
    p = rng.permutation(len(f)); h = len(p) // 2
    vals.append(rbf_mmd(f[p[:h]], f[p[h:]][:h])[0])
print("real val split-half CMMD: median %.5f  p10 %.5f  p90 %.5f" % (
    float(np.median(vals)), float(np.percentile(vals, 10)), float(np.percentile(vals, 90))))
