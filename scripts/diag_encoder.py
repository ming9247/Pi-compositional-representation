"""直接检查编码器内部：注意力是否真的分化、锚点偏置是否起作用。"""

import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, r"D:\Pi")
from pi.data.shapes3d import ShapesConfig, ShapesSubset
from pi.models.func_tokenizer import FuncConfig, FuncTokenizer
from pi.utils.common import device, set_seed


def main():
    set_seed(0)
    dev = device()
    cfg = ShapesConfig(subset_size=100, seed=0)
    ds = ShapesSubset(cfg, train=True)
    dl = torch.utils.data.DataLoader(ds, batch_size=32, shuffle=True, drop_last=True)

    fcfg = FuncConfig(image_size=64, n_slots=32, width=192, feat_dim=16, k_min=4)
    tok = FuncTokenizer(fcfg).to(dev)
    opt = torch.optim.AdamW(tok.parameters(), lr=3e-4, fused=True)

    x, _, _, _ = next(iter(dl))
    x = x.to(dev)
    enc = tok.encoder

    def probe(tag):
        with torch.no_grad():
            f = enc.stem(x)
            for blk in enc.blocks:
                f = blk(f)
            f = enc.norm(f).flatten(2).transpose(1, 2)
            q = enc.slots[None].expand(x.shape[0], -1, -1)
            content = torch.einsum("bkw,bgw->bkg", q, f) / math.sqrt(f.shape[-1])
            bias = enc.attn_bias[None]
            logits = content + bias
            a_space = torch.softmax(logits, dim=-1)
            a_comp = torch.softmax(a_space / 0.05, dim=1)
            attn = a_comp / a_comp.sum(-1, keepdim=True).clamp_min(1e-8)
            win = (a_comp.argmax(1) == torch.arange(32, device=dev)[None, :, None]).float().sum(-1)
            ent_s = -(a_space * a_space.clamp_min(1e-9).log()).sum(-1).mean()
            print(f"\n[{tag}]")
            print(f"  content logit std {content.std().item():.3f}  bias range [{bias.min().item():.2f},{bias.max().item():.2f}]")
            print(f"  a_space entropy   {ent_s.item():.3f} (max {math.log(64):.3f})")
            print(f"  a_space max/slot  {a_space.max(-1).values.mean().item():.4f}  (uniform {1/64:.4f})")
            print(f"  a_comp max/pos    {a_comp.max(1).values.mean().item():.4f}  (uniform {1/32:.4f})")
            print(f"  positions won per slot: min {win.min().item():.0f} med {win.median().item():.0f} max {win.max().item():.0f} (of 64)")
            mu, sigma, h, gate = enc(x)
            print(f"  mu   per-slot absmax: {mu.abs().amax(-1)[0][:8].tolist()}")
            print(f"  mu   overall range    : [{mu.min().item():.3f}, {mu.max().item():.3f}]")
            print(f"  sigma per-slot mean : {sigma.mean(-1)[0][:8].tolist()}")
            print(f"  anchors[:8]         : {enc.anchors[:8].tolist()}")

    import math
    probe("init")
    for step in range(400):
        x, _, _, _ = next(iter(dl))
        x = x.to(dev)
        rgb, prim, _ = tok(x, xy=torch.rand(32, 1024, 2, device=dev) * 2 - 1, k=24)
        loss = F.l1_loss(rgb.float(), x.reshape(32, -1, 3)[:, :1024] * 0 + 0.5)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    probe("after 400 steps")


if __name__ == "__main__":
    main()
