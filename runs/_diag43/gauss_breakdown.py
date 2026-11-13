import hashlib, json, sys
import numpy as np, torch
sys.path.insert(0, r"D:\Pi")
from pi.models.latent_patch import patchify

D = r"D:\Pi\runs\real\guofeng2430"; dev = "cuda"
man = json.load(open(D + r"\manifest.json", encoding="utf-8"))
L = torch.from_numpy(np.load(D + r"\latents.npy")).float()
cm = torch.tensor(man["latent_channel_mean"]).view(1,4,1,1); cs = torch.tensor(man["latent_channel_std"]).view(1,4,1,1)
Tok = patchify((L-cm)/cs); sp = json.load(open(D + r"\split.json"))
h = [hashlib.md5(x.tobytes()).hexdigest() for x in np.load(D + r"\latents.npy")]
trh = {h[i] for i in sp["train"]}
novel = [i for i in sp["val"] if h[i] not in trh]; leaked = [i for i in sp["val"] if h[i] in trh]
Tok_tr = Tok[torch.tensor(sp["train"])]

def gain(lam,t): return (t*lam-(1-t))/(t*t*lam+(1-t)**2)
X = Tok_tr.reshape(-1,64); mu = X.mean(0,keepdim=True).to(dev)
C = torch.cov((X-mu.cpu()).t()); lam,V = torch.linalg.eigh(C); lam=lam.clamp_min(1e-6).to(dev); V=V.to(dev)

@torch.no_grad()
def pv(idx):
    z1 = Tok[idx].to(dev); g = torch.Generator(device=dev).manual_seed(20240101); tot=cnt=0.0
    for s in range(0,z1.shape[0],64):
        b=z1[s:s+64]; n=b.shape[0]
        z0=torch.randn(b.shape,device=dev,generator=g)
        t=torch.rand(n,device=dev,generator=g).clamp(1e-3,1-1e-3)
        zt=(1-t[:,None,None])*z0+t[:,None,None]*b
        x=zt-t[:,None,None]*mu; c=x@V
        v=(c*gain(lam[None,None],t[:,None,None]))@V.t()+mu
        tot+=float(((v-(b-z0))**2).mean())*n; cnt+=n
    return tot/cnt

print("gauss-patch64 novel %.4f | leaked %.4f | all %.4f" % (pv(novel), pv(leaked), pv(list(novel)+list(leaked))))
