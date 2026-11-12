"""π 臂诊断：训几步让 adaLN-Zero 的门打开后，确认几何σ / 文本算子 / 概念头 g_c 都在收梯度。"""
import sys
sys.path.insert(0, r"D:\Pi")
import torch
import torch.nn.functional as F
from pi.models.arms_v2 import ArmConfig, build_arm

cfg = ArmConfig(width=256, depth=6)
m = build_arm("pi", cfg).cuda()
opt = torch.optim.AdamW(m.parameters(), lr=3e-4)
B = 8


def step():
    x1 = torch.randn(B, cfg.n_tokens, cfg.token_dim, device="cuda") * 0.7
    x0 = torch.randn_like(x1)
    t = torch.sigmoid(torch.randn(B, device="cuda"))
    tt = t[:, None, None]
    zt = (1 - tt) * x0 + tt * x1
    target = x1 - x0
    te = torch.randn(B, cfg.text_len, cfg.text_dim, device="cuda") * 0.5
    v, aux = m(zt, t, te, return_aux=True)
    loss = F.mse_loss(v, target) + 0.1 * F.binary_cross_entropy(
        aux["g"].clamp(1e-6, 1 - 1e-6), (torch.rand(B, cfg.n_concepts, device="cuda") > 0.5).float())
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()
    return float(loss)


for i in range(5):
    l = step()
print(f"after 5 warmup steps, loss={l:.4f}\n")

# 再 forward/backward 一次，检查梯度覆盖（此时门已打开）
step()
sd = dict(m.named_parameters())
print("grad coverage after warmup:")
ok = True
for name in ["operator.film.weight", "operator.lowrank.weight", "log_sigma",
             "concept.fc.weight", "blocks.0.self_attn.qkv.weight", "out.weight"]:
    p = sd[name]
    g = None if p.grad is None else float(p.grad.abs().sum())
    flag = "OK" if (g is not None and g > 0) else "DEAD"
    ok &= (g is not None and g > 0)
    print(f"  {name:32s} grad_sum={g:.3e}  {flag}")

print("\nRESULT:", "ALL COMPONENTS ACTIVE" if ok else "SOME DEAD COMPONENTS")
