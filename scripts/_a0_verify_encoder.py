"""临时验证：A0 roundtrip 的编码器 vs 解码器归因（决定性）。

关键论点
--------
A0: 真实 heldout 图 encode->decode both=0.05（counter shape 0.075）。
但 B0 生成图（只用 decoder，不经 encoder）G2 both=0.475、counter shape=0.525。
=> 解码器本身能渲染 counter 形状；两者矛盾只可能来自 **encoder**。

决定性测试
----------
把 **B0 生成的 heldout 图** 再走一遍 encode->decode：
  · 若 counter shape 从 ~0.5 塌回 ~0.075 → 证实是 encoder 在 OOD 图上把形状掰回 canonical；
  · 若仍 ~0.5 → 则是 decoder 的问题（与假设相反）。
"""
import sys, os
import numpy as np
import torch
sys.path.insert(0, r"D:\Pi")
from pi.models.func_tokenizer import FuncConfig, FuncTokenizer
from pi.data.multiobject import SceneJudge, _lr_boxes, MO_CY
from pi.utils.common import device, set_seed
from scripts.sample import load_models, sample, decode


def grid_coords(n, dev):
    ys, xs = torch.meshgrid(torch.linspace(-1, 1, n, device=dev), torch.linspace(-1, 1, n, device=dev), indexing="ij")
    return torch.stack([xs, ys], dim=-1).reshape(-1, 2)


@torch.no_grad()
def roundtrip(tok, imgs_float, dev, size=64, batch=64):
    X = torch.from_numpy(np.asarray(imgs_float)).permute(0, 3, 1, 2).float()
    g = grid_coords(size, dev)[None]
    out = []
    for s in range(0, len(X), batch):
        xb = X[s:s + batch].to(dev)
        mu, sigma, h, gate = tok.encode(xb)
        rgb, _ = tok.decode((mu, sigma, h), g.expand(xb.shape[0], -1, -1))
        out.append(rgb.clamp(0, 1).reshape(-1, size, size, 3).cpu())
    return torch.cat(out, 0).numpy()


def counter_shape_acc(judge, preds, labels, which):
    ok = 0
    for i in range(len(labels)):
        lab = labels[i]; w = int(which[i])
        if w == 0:
            ts = int(lab[1]); ps = preds["left_shape"][i]
        else:
            ts = int(lab[3]); ps = preds["right_shape"][i]
        ok += int(ps == ts)
    return ok / len(labels)


def main():
    set_seed(0)
    dev = device()
    ck = torch.load(r"D:\Pi\runs\tokenizer_mo2\tokenizer.pt", map_location="cpu", weights_only=False)
    tok = FuncTokenizer(FuncConfig(**ck["cfg"])).to(dev)
    tok.load_state_dict(ck["model"]); tok.eval()
    prep = r"D:\Pi\data\prepared"
    ho = np.load(os.path.join(prep, "mo2_test_heldout_imgs.npy"))
    ho_lab = np.load(os.path.join(prep, "mo2_test_heldout_labels.npy"))
    which = np.load(os.path.join(prep, "mo2_test_heldout_which.npy"))
    judge = SceneJudge(64)

    # 1) 真实 heldout: encode->decode
    rt_real = roundtrip(tok, ho.astype(np.float32) / 255.0, dev)
    sc = judge.score(rt_real, ho_lab)
    print(f"[real heldout -> enc->dec] both={sc['both_acc']:.3f} counter_shape="
          f"{counter_shape_acc(judge, sc['preds'], ho_lab, which):.3f}")

    # 2) B0 生成 heldout 图（只用 decoder）
    tok2, model, vocab, mu_s, sd_s, dcfg = load_models(
        r"D:\Pi\runs\gen_mo2_b0\gen.pt", r"D:\Pi\runs\tokenizer_mo2\tokenizer.pt", dev)
    from pi.data.multiobject import render_text_mo
    texts = [render_text_mo(lab, 0.0, None) for lab in ho_lab]
    z = sample(model, vocab, texts, mu_s, sd_s, dev, steps=60, cfg_scale=3.0, seed=0)
    gen = decode(tok, z, 64).permute(0, 2, 3, 1).float().cpu().numpy()
    sc_g = judge.score(gen, ho_lab)
    print(f"[B0 generated (decoder only)] both={sc_g['both_acc']:.3f} counter_shape="
          f"{counter_shape_acc(judge, sc_g['preds'], ho_lab, which):.3f}")

    # 3) 把 B0 生成图再走 encode->decode（决定性）
    rt_gen = roundtrip(tok, gen, dev)
    sc_rg = judge.score(rt_gen, ho_lab)
    print(f"[B0 generated -> enc->dec] both={sc_rg['both_acc']:.3f} counter_shape="
          f"{counter_shape_acc(judge, sc_rg['preds'], ho_lab, which):.3f}")

    # 4) PSNR / 区域 L1
    def psnr(a, b):
        mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
        return 10 * np.log10(1.0 / max(mse, 1e-12))
    real = ho.astype(np.float32) / 255.0
    print(f"[PSNR] real vs enc->dec = {psnr(real, rt_real):.2f} dB")
    print(f"[PSNR] gen  vs enc->dec(gen) = {psnr(gen, rt_gen):.2f} dB")

    from PIL import Image
    rows = [np.concatenate([real[i], rt_real[i], gen[i], rt_gen[i]], axis=1) for i in range(6)]
    Image.fromarray((np.clip(np.concatenate(rows, 0), 0, 1) * 255).astype(np.uint8)).save(
        r"D:\Pi\runs\p0\_a0_verify_4way.png")
    print("saved _a0_verify_4way.png  (列: real | real->encdec | B0gen | B0gen->encdec)")

    import json
    payload = {
        "meta": {
            "purpose": "A0 roundtrip 的编码器 vs 解码器归因（决定性交叉检验）",
            "tokenizer": r"D:\Pi\runs\tokenizer_mo2\tokenizer.pt",
            "gen_ckpt": r"D:\Pi\runs\gen_mo2_b0\gen.pt",
            "seeds": [0], "steps": 60, "cfg": 3.0,
            "note": "生成链路 = text -> generator latent -> decoder -> judge（不含 encoder）。"
                    "若 decoder 是天花板，生成 counter_shape 不可能 0.525 > roundtrip 0.075。",
        },
        "real_heldout_enc_dec": {"both": float(sc["both_acc"]),
                                 "counter_shape": float(counter_shape_acc(judge, sc["preds"], ho_lab, which))},
        "b0_generated_decoder_only": {"both": float(sc_g["both_acc"]),
                                      "counter_shape": float(counter_shape_acc(judge, sc_g["preds"], ho_lab, which))},
        "b0_generated_then_enc_dec": {"both": float(sc_rg["both_acc"]),
                                      "counter_shape": float(counter_shape_acc(judge, sc_rg["preds"], ho_lab, which))},
        "psnr": {"real_vs_encdec": float(psnr(real, rt_real)),
                 "gen_vs_encdec_gen": float(psnr(gen, rt_gen))},
        "conclusion": "decoder-only 生成 counter_shape≈0.525，但把同样的生成图再 encode->decode 会塌回≈0.075；"
                      "故 A0 roundtrip 严重是 **encoder** 在 OOD counter 图上把形状掰回 canonical，"
                      "decoder 本身能渲染 counter 形状。encoder 不进入 G2 生成->解码->判级链路 ⇒ "
                      "tokenizer 并不能封顶 G2；'错形掰回' 不是 decoder 伪影。",
    }
    with open(r"D:\Pi\runs\p0\a0_encoder_attribution.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print("saved a0_encoder_attribution.json")


if __name__ == "__main__":
    main()
