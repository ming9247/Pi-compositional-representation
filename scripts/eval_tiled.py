"""评测 Tiled-π 生成器（128² / 2×2 tiles）：采样 tiled tokens → 逐格解码 → 拼回 → SceneJudge G1/G2。"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, r"D:\Pi")
from pi.data.multiobject import SceneJudge, build_mo_vocab, render_text_mo  # noqa: E402
from pi.models.dit import DiTConfig, MMDiTMicro  # noqa: E402
from pi.models.func_tokenizer import FuncConfig, FuncTokenizer  # noqa: E402
from pi.models.text_encoder import TextEncoder  # noqa: E402
from pi.utils.common import device, set_seed  # noqa: E402

PREP = r"D:\Pi\data\prepared"


def grid64(dev):
    ys, xs = torch.meshgrid(torch.linspace(-1, 1, 64, device=dev), torch.linspace(-1, 1, 64, device=dev), indexing="ij")
    return torch.stack([xs.reshape(-1), ys.reshape(-1)], dim=-1)


@torch.no_grad()
def sample_z(model, vocab, texts, mu_s, sd_s, dev, steps=60, cfg=3.0, uncond="a shape", seed=0):
    gg = torch.Generator(device=dev).manual_seed(seed)
    n = len(texts); K = model.cfg.n_slots; d = model.cfg.prim_dim
    z = torch.randn(n, K, d, device=dev, generator=gg)
    def emb(ts):
        ids, msks = [], []
        for t in ts:
            i, m = vocab.encode(t, max_len=model.cfg.text_len); ids.append(i); msks.append(m)
        return (torch.tensor(np.array(ids, np.int64), device=dev), torch.tensor(np.array(msks, bool), device=dev))
    ci, cm = emb(texts); ui, um = emb([uncond] * n)
    ce = model.text_encoder(ci, cm); ue = model.text_encoder(ui, um)
    dt = 1.0 / steps
    for i in range(steps):
        t = torch.full((n,), i * dt, device=dev)
        vc = model(z, t, text_emb=ce); vu = model(z, t, text_emb=ue)
        z = z + dt * (vu + cfg * (vc - vu))
    return z * sd_s + mu_s


@torch.no_grad()
def decode_tiled(dec, z, nt, KT, res):
    """z (N, nt*nt*KT,D) -> imgs (N,res,res,3)"""
    N = z.shape[0]; out = torch.zeros(N, 3, res, res, device=z.device)
    for i in range(N):
        for r in range(nt):
            for c in range(nt):
                t0 = (r * nt + c) * KT
                img = dec(z[i:i + 1, t0:t0 + KT])          # (1,3,64,64)
                out[i:i + 1, :, r * 64:(r + 1) * 64, c * 64:(c + 1) * 64] = img
    return out.permute(0, 2, 3, 1).clamp(0, 1).cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--prefix", default="mo2_128")
    ap.add_argument("--res", type=int, default=128)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--seeds_g1", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--seeds_g2", nargs="+", type=int, default=list(range(10)))
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--cfg", type=float, default=3.0)
    args = ap.parse_args()
    set_seed(0); dev = device(); os.makedirs(args.outdir, exist_ok=True)
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    dd = dict(ck["dcfg"]); [dd.pop(k, None) for k in ("route_mask", "route_kind", "route_filter")]
    dcfg = DiTConfig(**dd)
    vocab = build_mo_vocab(); vocab.itos = ck["vocab"]; vocab.stoi = {w: i for i, w in enumerate(vocab.itos)}
    tenc = TextEncoder(len(vocab), max_len=dcfg.text_len, width=dcfg.text_width, depth=dcfg.text_depth, heads=dcfg.heads)
    model = MMDiTMicro(dcfg, tenc).to(dev); model.load_state_dict(ck["model"]); model.eval()
    mu_s, sd_s = ck["stats"]; mu_s = torch.as_tensor(mu_s, device=dev).float().view(1, 1, -1); sd_s = torch.as_tensor(sd_s, device=dev).float().view(1, 1, -1)
    from scripts.tiled_tok import load_tok
    tok_kind = ck.get("tok_kind", "func"); KT = ck.get("KT", 32)
    enc, dec, _kt, _dim = load_tok(ck["tokenizer"], dev, tok_kind)
    nt = ck.get("nt", args.res // 64)

    seen_lab = np.load(os.path.join(PREP, f"{args.prefix}_test_seen_labels.npy"))
    ho_lab = np.load(os.path.join(PREP, f"{args.prefix}_test_heldout_labels.npy"))
    which = np.load(os.path.join(PREP, f"{args.prefix}_test_heldout_which.npy"))
    judge = SceneJudge(res=args.res)

    def gen_all(labels, seeds):
        texts = [render_text_mo(l, 0.0, None) for l in labels]
        outs = []
        for s in seeds:
            z = sample_z(model, vocab, texts, mu_s, sd_s, dev, args.steps, args.cfg, seed=int(s))
            outs.append(decode_tiled(dec, z, nt, KT, args.res))
        return np.stack(outs, 0)

    g1 = gen_all(seen_lab, args.seeds_g1); g2 = gen_all(ho_lab, args.seeds_g2)
    G1 = float(np.mean([judge.score(g1[s], seen_lab)["both_acc"] for s in range(g1.shape[0])]))
    sc2 = [judge.score(g2[s], ho_lab) for s in range(g2.shape[0])]
    G2 = float(np.mean([s["both_acc"] for s in sc2]))
    hue = shape = n = 0
    for sc in sc2:
        pr = sc["preds"]
        for i in range(len(ho_lab)):
            j = int(which[i])
            if j == 0: th, ts, ph, psh = ho_lab[i][0], ho_lab[i][1], pr["left_hue"][i], pr["left_shape"][i]
            else: th, ts, ph, psh = ho_lab[i][2], ho_lab[i][3], pr["right_hue"][i], pr["right_shape"][i]
            hue += int(ph == th); shape += int(psh == ts); n += 1
    out = {"G1": G1, "G2": G2, "cnt_hue": hue / n, "cnt_shape": shape / n, "nt": nt}
    print(json.dumps(out, ensure_ascii=False, indent=2))
    json.dump(out, open(os.path.join(args.outdir, "eval.json"), "w"), ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
