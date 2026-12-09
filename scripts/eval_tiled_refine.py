"""生成端验证：把解码端 conv refiner 接到 Tiled-π 生成器输出上，测 G1/G2（组合泛化）。

关键约束：生成只有互不重叠的 4×(64²) tile → **无重叠冗余**，refiner 只能"单帧清理/锐化"，
拿不到重建实验里"重叠冗余+精修"的 43.5dB 红利。本实验就是要看：在没有冗余的生成域，
refiner 到底帮不帮 G1/G2。

做法：
  1. 用 train 标签生成一批图（生成分布），GT 用 render_scene_label 按标签渲染；
  2. 在 (生成拼接图 → GT) 上训 refiner（train 域，GT 监督）；
  3. 在 test（seen=G1 / heldout=G2）上：生成 → 原始 vs 精修 → SceneJudge 对比。
"""
import sys, os, argparse, json, time
import numpy as np
import torch
import torch.nn.functional as F
sys.path.insert(0, r"D:\Pi")
from pi.data.multiobject import (SceneJudge, build_mo_vocab, render_text_mo, render_scene_label)
from pi.models.dit import DiTConfig, MMDiTMicro
from pi.models.text_encoder import TextEncoder
from pi.utils.common import device, set_seed
from scripts.tiled_tok import load_tok
from scripts.eval_tiled import sample_z, decode_tiled
from scripts.exp_refiner import Refiner, grad_loss

PREP = r"D:\Pi\data\prepared"
OUT = r"D:\Pi\runs\griddecode_diag"


def to_torch(npy, dev):
    return torch.from_numpy(npy).permute(0, 3, 1, 2).float().to(dev)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=r"D:\Pi\runs\pi_transfer_diag\tiled_gen\gen.pt")
    ap.add_argument("--prefix", default="mo2_128")
    ap.add_argument("--res", type=int, default=128)
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--cfg", type=float, default=3.0)
    ap.add_argument("--refsteps", type=int, default=4000)
    ap.add_argument("--refbatch", type=int, default=8)
    ap.add_argument("--seeds_g1", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--seeds_g2", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--gen_seed_train", type=int, default=999)
    args = ap.parse_args()
    set_seed(0); dev = device()

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    dd = dict(ck["dcfg"]); [dd.pop(k, None) for k in ("route_mask", "route_kind", "route_filter")]
    dcfg = DiTConfig(**dd)
    vocab = build_mo_vocab(); vocab.itos = ck["vocab"]; vocab.stoi = {w: i for i, w in enumerate(vocab.itos)}
    tenc = TextEncoder(len(vocab), max_len=dcfg.text_len, width=dcfg.text_width, depth=dcfg.text_depth, heads=dcfg.heads)
    model = MMDiTMicro(dcfg, tenc).to(dev); model.load_state_dict(ck["model"]); model.eval()
    mu_s, sd_s = ck["stats"]
    mu_s = torch.as_tensor(mu_s, device=dev).float().view(1, 1, -1)
    sd_s = torch.as_tensor(sd_s, device=dev).float().view(1, 1, -1)
    tok_kind = ck.get("tok_kind", "func"); KT = ck.get("KT", 32); nt = ck.get("nt", args.res // 64)
    enc, dec, _kt, _dim = load_tok(ck["tokenizer"], dev, tok_kind)

    def gen(labels, seed):
        texts = [render_text_mo(l, 0.0, None) for l in labels]
        outs = []
        for i in range(0, len(texts), 128):
            z = sample_z(model, vocab, texts[i:i + 128], mu_s, sd_s, dev, args.steps, args.cfg, seed=seed)
            outs.append(decode_tiled(dec, z, nt, KT, args.res))
        return np.concatenate(outs, 0)

    # ---- 1) 生成 train 图 + GT，训 refiner ----
    tr_lab = np.load(os.path.join(PREP, f"{args.prefix}_train_labels.npy"))
    print(f"生成了 {len(tr_lab)} 张 train 图用于训 refiner ...", flush=True)
    t0 = time.time()
    gtr = to_torch(gen(tr_lab, args.gen_seed_train), dev)
    gt_img = np.stack([render_scene_label(l, res=args.res) for l in tr_lab]).astype(np.float32)
    gtr_gt = to_torch(gt_img, dev)
    print(f"  生成耗时 {time.time()-t0:.0f}s  gen_std={gtr.std():.3f}", flush=True)

    print("训 refiner ...", flush=True)
    net = Refiner().to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.refsteps)
    N = gtr.shape[0]; t0 = time.time(); net.train()
    for step in range(1, args.refsteps + 1):
        idx = torch.randint(0, N, (args.refbatch,), device=dev)
        x = gtr[idx]; t = gtr_gt[idx]
        y = net(x)
        loss = F.l1_loss(y, t) + 0.5 * grad_loss(y, t)
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step(); sched.step()
        if step % 1000 == 0:
            print(f"  step {step}/{args.refsteps} loss {loss.item():.4f} {step/(time.time()-t0):.1f} it/s", flush=True)
    net.eval()

    def refine(npy):
        x = to_torch(npy, dev); outs = []
        with torch.no_grad():
            for i in range(0, x.shape[0], 8):
                outs.append(net(x[i:i + 8]).clamp(0, 1).cpu())
        return torch.cat(outs, 0).permute(0, 2, 3, 1).numpy()

    # ---- 2) 评估 G1 / G2：原始 vs 精修 ----
    judge = SceneJudge(res=args.res)
    seen_lab = np.load(os.path.join(PREP, f"{args.prefix}_test_seen_labels.npy"))
    ho_lab = np.load(os.path.join(PREP, f"{args.prefix}_test_heldout_labels.npy"))
    which = np.load(os.path.join(PREP, f"{args.prefix}_test_heldout_which.npy"))

    def score_split(labels, seeds, cnt=True):
        raw_both, ref_both = [], []
        hue = shape = nn = 0
        for s in seeds:
            imgs = gen(labels, s)
            r = refine(imgs)
            sc_r = judge.score(imgs, labels); sc_f = judge.score(r, labels)
            raw_both.append(sc_r["both_acc"]); ref_both.append(sc_f["both_acc"])
            if cnt:
                for i in range(len(labels)):
                    j = int(which[i]); pr = sc_f["preds"]
                    if j == 0:
                        th, ts, ph, psh = labels[i][0], labels[i][1], pr["left_hue"][i], pr["left_shape"][i]
                    else:
                        th, ts, ph, psh = labels[i][2], labels[i][3], pr["right_hue"][i], pr["right_shape"][i]
                    hue += int(ph == th); shape += int(psh == ts); nn += 1
        out = {"raw_both": float(np.mean(raw_both)), "ref_both": float(np.mean(ref_both))}
        if cnt:
            out["ref_cnt_hue"] = hue / nn; out["ref_cnt_shape"] = shape / nn
        return out

    print("\n评估 G1（seen）...", flush=True)
    g1 = score_split(seen_lab, args.seeds_g1, cnt=False)
    print("评估 G2（heldout 反组合）...", flush=True)
    g2 = score_split(ho_lab, args.seeds_g2, cnt=True)

    res = {"ckpt": args.ckpt, "res": args.res, "nt": nt,
           "G1": g1, "G2": g2,
           "note": "生成域仅'单帧refiner'（无重叠冗余）"}
    print("\n" + json.dumps(res, ensure_ascii=False, indent=2))
    diag = {
        "raw_G1": g1["raw_both"], "ref_G1": g1["ref_both"],
        "raw_G2": g2["raw_both"], "ref_G2": g2["ref_both"],
        "ref_G2_shape": g2["ref_cnt_shape"], "ref_G2_hue": g2["ref_cnt_hue"],
    }
    json.dump(diag, open(os.path.join(OUT, "gen_refine_128.json"), "w"), ensure_ascii=False, indent=2)
    print("saved", os.path.join(OUT, "gen_refine_128.json"))


if __name__ == "__main__":
    main()
