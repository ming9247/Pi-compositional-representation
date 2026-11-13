"""修正版：先把输出层/ada_out 随机化（默认零初始化会让所有臂输出恒 0，测不出差异），
再检验各臂对网格旋转/翻转的等变性 = 是否编码了绝对位置。"""
from __future__ import annotations
import sys
import torch
sys.path.insert(0, r"D:\Pi")
from pi.models.arms_v2 import ArmConfig, build_arm

torch.manual_seed(0)
base = dict(n_tokens=64, token_dim=64, text_dim=768, text_len=77, width=64, depth=2, heads=4)
emb = torch.randn(2, 77, 768)
mask = torch.ones(2, 77, dtype=torch.bool)
x = torch.randn(2, 64, 64)
t = torch.tensor([0.3, 0.7])
g = 8
idx = torch.arange(64).view(g, g)
perm_rot = idx.t().flip(0).reshape(-1)
perm_flip = idx.flip(1).reshape(-1)

for arm in ["pi", "pi_v2a", "pi_v2b", "dit", "mmdit"]:
    torch.manual_seed(1)
    m = build_arm(arm, ArmConfig(**base)).eval()
    with torch.no_grad():                      # 打破零初始化
        for name, p in m.named_parameters():
            if p.dim() >= 1 and (p.shape[-1] == 64 or name.endswith("bias")):
                p.normal_(0, 0.05)
    with torch.no_grad():
        y = m(x, t, emb, text_mask=mask)
        y_rot = m(x[:, perm_rot], t, emb, text_mask=mask)
        y_flip = m(x[:, perm_flip], t, emb, text_mask=mask)
    out_std = y.std().item()
    d_rot = (y_rot - y[:, perm_rot]).abs().max().item()
    d_flip = (y_flip - y[:, perm_flip]).abs().max().item()
    print(f"{arm:7s} out_std={out_std:.3f} | rot90 maxdiff={d_rot:.3e} | hflip maxdiff={d_flip:.3e} | "
          f"{'EQUIVARIANT(无绝对位置)' if d_rot < 1e-4 and d_flip < 1e-4 else 'position-aware'}")
