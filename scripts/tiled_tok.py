"""Tiled tokenizer adapter: 统一 func(π-T) 与 a2cb(factorized occupancy×color) 两种 per-tile tokenizer。
返回 (encode, decode, n_tokens_per_tile, token_dim)：
  encode(x: (B,3,64,64)) -> (B,K,D)
  decode(tokens: (B,K,D)) -> (B,3,64,64) in [0,1]
"""
import torch

from pi.models.func_tokenizer import FuncConfig, FuncTokenizer


def _grid64(dev):
    ys, xs = torch.meshgrid(torch.linspace(-1, 1, 64, device=dev), torch.linspace(-1, 1, 64, device=dev), indexing="ij")
    return torch.stack([xs.reshape(-1), ys.reshape(-1)], dim=-1)


def load_tok(path, dev, kind="func"):
    if kind == "func":
        ck = torch.load(path, map_location="cpu", weights_only=False)
        cfg = FuncConfig(**ck["cfg"]); m = FuncTokenizer(cfg).to(dev); m.load_state_dict(ck["model"]); m.eval()
        for p in m.parameters():
            p.requires_grad_(False)
        g = _grid64(dev)

        def enc(x):
            mu, sg, h, _ = m.encode(x)
            return torch.cat([mu, sg, h], -1)

        def dec(tokens):
            mu, sg, h = tokens[..., :2], tokens[..., 2:4].clamp(1e-3, 1.0), tokens[..., 4:]
            rgb, _ = m.decode((mu, sg, h), g[None].expand(tokens.shape[0], -1, -1))
            return rgb.reshape(-1, 64, 64, 3).permute(0, 3, 1, 2)

        return enc, dec, int(m.cfg.n_slots), int(m.cfg.n_slots and 4 + m.cfg.feat_dim)
    else:  # a2cb / a2 / a3 via ae_registry
        from pi.models.ae_registry import load_ae
        ae, _k, _c, _mu, _sd = load_ae(path, dev)

        def enc(x):
            return ae.encode(x)

        def dec(tokens):
            return ae.decode(tokens)

        return enc, dec, int(ae.n_tokens), int(ae.latent_ch)
