"""在"真留出 81 张"vs"与训练集重复的 149 张"上分别重算 val-flow-loss。
用途：量化 docs/42 的 val 曲线被重复图抬高了多少。"""
import hashlib, json, sys
import numpy as np, torch
sys.path.insert(0, r"D:\Pi")
from pi.models.arms_v2 import ArmConfig, build_arm
from pi.models.latent_patch import patchify

D = r"D:\Pi\runs\real\guofeng2430"; dev = torch.device("cuda")
man = json.load(open(D + r"\manifest.json", encoding="utf-8"))
L = torch.from_numpy(np.load(D + r"\latents.npy")).float()
cm = torch.tensor(man["latent_channel_mean"]).view(1,4,1,1); cs = torch.tensor(man["latent_channel_std"]).view(1,4,1,1)
Tok = patchify((L-cm)/cs); sp = json.load(open(D + r"\split.json"))
h = [hashlib.md5(x.tobytes()).hexdigest() for x in np.load(D + r"\latents.npy")]
trh = {h[i] for i in sp["train"]}
novel = [i for i in sp["val"] if h[i] not in trh]
leaked = [i for i in sp["val"] if h[i] in trh]
z = np.load(D + r"\text_emb.npz"); EMB = torch.from_numpy(z["emb"]); MASK = torch.from_numpy(z["mask"])

@torch.no_grad()
def pval(m, idx):
    z1 = Tok[idx].to(dev); emb = EMB[idx].to(dev); msk = MASK[idx].to(dev)
    g = torch.Generator(device=dev).manual_seed(20240101); tot=cnt=0.0
    for s in range(0, z1.shape[0], 64):
        b = z1[s:s+64]; n = b.shape[0]
        z0 = torch.randn(b.shape, device=dev, generator=g)
        t = torch.rand(n, device=dev, generator=g).clamp(1e-3, 1-1e-3)
        zt = (1-t[:,None,None])*z0 + t[:,None,None]*b
        with torch.autocast("cuda", dtype=torch.bfloat16):
            v = m(zt, t, emb[s:s+n].float(), text_mask=msk[s:s+n])
        tot += float(((v.float()-(b-z0))**2).mean())*n; cnt += n
    return tot/cnt

print(f"novel={len(novel)} leaked={len(leaked)}")
for run in ["pi_s0","pi_v2a_s1","pi_v2b_s0","dit_s0","mmdit_s0"]:
    ck = torch.load(rf"D:\Pi\runs\_full\{run}\model.pt", map_location="cpu", weights_only=False)
    m = build_arm(ck["args"]["arm"], ArmConfig(**ck["cfg"])).to(dev).eval(); m.load_state_dict(ck["model"])
    print("%-10s novel %.4f | leaked %.4f" % (run, pval(m, novel), pval(m, leaked)), flush=True)
    del m; torch.cuda.empty_cache()
