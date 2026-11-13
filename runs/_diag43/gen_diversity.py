"""生成端多样性（潜空间口径）：每臂 96 条 val caption × 2 个 seed × 40 步，
算同 caption 换 seed 的 RMS 距离，并与真实"同 caption 不同图"的 1.37 对照。
同时算生成图到训练集最近邻距离（记忆化代理）。"""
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
sel = torch.tensor(novel[:96])
Xtr = Tok[torch.tensor(sp["train"])].reshape(len(sp["train"]), -1).to(dev)
z = np.load(D + r"\text_emb.npz"); EMB = torch.from_numpy(z["emb"]).to(dev); MASK = torch.from_numpy(z["mask"]).to(dev)
emb = EMB[sel]; msk = MASK[sel]

@torch.no_grad()
def gen(m, seed, steps=40, bs=32):
    g = torch.Generator(device=dev).manual_seed(seed)
    zz = torch.randn(emb.shape[0], 64, 64, device=dev, generator=g)
    for i in range(steps):
        t = torch.full((emb.shape[0],), i/steps, device=dev)
        out = []
        for s in range(0, zz.shape[0], bs):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out.append(m(zz[s:s+bs], t[s:s+bs], emb[s:s+bs].float(), text_mask=msk[s:s+bs]).float())
        zz = zz + torch.cat(out)/steps
    return zz.reshape(emb.shape[0], -1)

for run in ["pi_s0","pi_v2a_s1","pi_v2b_s0","dit_s0","mmdit_s0"]:
    ck = torch.load(rf"D:\Pi\runs\_full\{run}\model.pt", map_location="cpu", weights_only=False)
    m = build_arm(ck["args"]["arm"], ArmConfig(**ck["cfg"])).to(dev).eval(); m.load_state_dict(ck["model"])
    a = gen(m, 0); b = gen(m, 1)
    seed_pair = float(((a-b).norm(dim=1)/4096**0.5).median())
    d = torch.cdist(a, Xtr)/4096**0.5
    nn = float(d.min(1).values.median())
    spread = float(torch.cdist(a, a)[torch.triu_indices(len(a),len(a),offset=1)[0], torch.triu_indices(len(a),len(a),offset=1)[1]].median()/4096**0.5)
    print("%-10s seed_pair_RMS %.3f | NN_train %.3f | cross-caption spread %.3f | std %.3f" % (run, seed_pair, nn, spread, float(a.std())), flush=True)
    del m; torch.cuda.empty_cache()
