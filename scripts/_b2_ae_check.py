"""B2 T-Patch 表征/解码器天花板检查（类比 A0）：
 · 真实 heldout 图 → AE encode→decode → 判 counter shape（编码器是否 OOD 塌）；
 · B2 生成图（decoder-only）→ 判 counter shape（已知）；
 · B2 生成图 → AE encode→decode → 判 counter shape（再编码是否塌）。
"""
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, r"D:\Pi")
from pi.data.multiobject import SceneJudge, render_text_mo  # noqa: E402
from pi.models.patch_ae import PatchAE, PatchAEConfig  # noqa: E402
from pi.utils.common import device  # noqa: E402
from scripts.p2_b2_eval import load_b2, sample_tpatch, gen_all  # noqa: E402


@torch.no_grad()
def ae_roundtrip(ae, imgs_uint8_or_float, dev):
    x = np.asarray(imgs_uint8_or_float)
    if x.max() > 1.5:
        x = x.astype(np.float32) / 255.0
    X = torch.from_numpy(x).permute(0, 3, 1, 2).float().to(dev)
    z = ae.encode(X)
    rec = ae.decode(z).clamp(0, 1).permute(0, 2, 3, 1).cpu().numpy()
    return rec


def counter_shape_acc(preds, labels, which):
    ok = 0
    for i in range(len(labels)):
        w = int(which[i])
        ts = int(labels[i][1]) if w == 0 else int(labels[i][3])
        ps = preds["left_shape"][i] if w == 0 else preds["right_shape"][i]
        ok += int(ps == ts)
    return ok / len(labels)


def main():
    dev = device()
    prep = r"D:\Pi\data\prepared"
    ho = np.load(os.path.join(prep, "mo2_test_heldout_imgs.npy")).astype(np.float32) / 255.0
    ho_lab = np.load(os.path.join(prep, "mo2_test_heldout_labels.npy"))
    which = np.load(os.path.join(prep, "mo2_test_heldout_which.npy"))
    ae_path = r"D:\Pi\runs\tokenizer_patch_mo2\patch_ae.pt"
    ck = torch.load(ae_path, map_location="cpu", weights_only=False)
    ae = PatchAE(PatchAEConfig(**ck["cfg"])).to(dev); ae.load_state_dict(ck["model"]); ae.eval()
    judge = SceneJudge(64)

    rt = ae_roundtrip(ae, ho, dev)
    sc = judge.score(rt, ho_lab)
    print(f"[real heldout -> AE enc->dec] both={sc['both_acc']:.3f} counter_shape={counter_shape_acc(sc['preds'],ho_lab,which):.3f}")

    # B2 s0 生成
    ae2, model, vocab, mu_s, sd_s, dcfg = load_b2(r"D:\Pi\runs\gen_mo2_tpatch_s0\gen.pt", ae_path, dev)
    gen = gen_all(ae2, model, vocab, mu_s, sd_s, dev, ho_lab, [0], 60, 3.0)[0]
    scg = judge.score(gen, ho_lab)
    print(f"[B2 gen (decoder only)] both={scg['both_acc']:.3f} counter_shape={counter_shape_acc(scg['preds'],ho_lab,which):.3f}")

    rtg = ae_roundtrip(ae2, gen, dev)
    scr = judge.score(rtg, ho_lab)
    print(f"[B2 gen -> AE enc->dec] both={scr['both_acc']:.3f} counter_shape={counter_shape_acc(scr['preds'],ho_lab,which):.3f}")

    out = {"ae_roundtrip_real": {"both": float(sc["both_acc"]), "counter_shape": float(counter_shape_acc(sc["preds"], ho_lab, which))},
           "b2_gen_decoder_only": {"both": float(scg["both_acc"]), "counter_shape": float(counter_shape_acc(scg["preds"], ho_lab, which))},
           "b2_gen_then_ae_roundtrip": {"both": float(scr["both_acc"]), "counter_shape": float(counter_shape_acc(scr["preds"], ho_lab, which))}}
    with open(r"D:\Pi\runs\p2\b2_ae_check.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print("saved b2_ae_check.json")


if __name__ == "__main__":
    main()
