"""通用 AE 天花板检查：真实 heldout roundtrip vs 生成图 decoder-only 的 counter shape。"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, r"D:\Pi")
from pi.data.multiobject import SceneJudge  # noqa: E402
from pi.models.patch_ae import PatchAE, PatchAEConfig  # noqa: E402
from pi.utils.common import device  # noqa: E402
from scripts.p2_b2_eval import load_b2, gen_all  # noqa: E402


@torch.no_grad()
def ae_roundtrip(ae, imgs, dev):
    x = np.asarray(imgs)
    if x.max() > 1.5:
        x = x.astype(np.float32) / 255.0
    X = torch.from_numpy(x).permute(0, 3, 1, 2).float().to(dev)
    rec = ae.decode(ae.encode(X)).clamp(0, 1).permute(0, 2, 3, 1).cpu().numpy()
    return rec


def cs(preds, labels, which):
    ok = 0
    for i in range(len(labels)):
        w = int(which[i]); ts = int(labels[i][1]) if w == 0 else int(labels[i][3])
        ps = preds["left_shape"][i] if w == 0 else preds["right_shape"][i]
        ok += int(ps == ts)
    return ok / len(labels)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ae", required=True)
    ap.add_argument("--gen", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    dev = device()
    prep = r"D:\Pi\data\prepared"
    ho = np.load(os.path.join(prep, "mo2_test_heldout_imgs.npy")).astype(np.float32) / 255.0
    ho_lab = np.load(os.path.join(prep, "mo2_test_heldout_labels.npy"))
    which = np.load(os.path.join(prep, "mo2_test_heldout_which.npy"))
    ae, model, vocab, mu_s, sd_s, dcfg = load_b2(args.gen, args.ae, dev)
    judge = SceneJudge(64)
    rt = ae_roundtrip(ae, ho, dev)
    sc = judge.score(rt, ho_lab)
    gen = gen_all(ae, model, vocab, mu_s, sd_s, dev, ho_lab, [0], 60, 3.0)[0]
    scg = judge.score(gen, ho_lab)
    out = {"ae": args.ae, "gen": args.gen,
           "ae_roundtrip_real": {"both": float(sc["both_acc"]), "counter_shape": float(cs(sc["preds"], ho_lab, which))},
           "gen_decoder_only": {"both": float(scg["both_acc"]), "counter_shape": float(cs(scg["preds"], ho_lab, which))}}
    print(json.dumps(out, ensure_ascii=False, indent=2))
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
