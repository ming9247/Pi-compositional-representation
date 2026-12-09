"""方案A：A2-CB 容量扫描（res=256, n_slots ∈ {32,48,64}）。
逐 arm 训练 tokenizer（同配置 lumnorm/6000步/batch12），测：
  (a) val 重建 PSNR
  (b) tokenizer roundtrip G1(seen)/G2(heldout)/cnt_shape（encode GT→decode→SceneJudge）
找"表示容量→保真/组合"的拐点。省显存：逐 arm 训练、用完即释放。
用法： & $py scripts\sweep_a2cb_slots.py --res 256 --slots 32 48 64 --steps 6000 --batch 12
"""
import sys, json, time, argparse, math
from types import SimpleNamespace
import numpy as np
import torch
import torch.nn.functional as F
sys.path.insert(0, r"D:\Pi")
from pi.utils.common import device, set_seed
from pi.data.multiobject import background_map, SceneJudge
from scripts.train_tokenizer_factorized import build_model, batch_loss, load_imgs, evaluate
from scripts.diag_probe import psnr_t, hf_ratio

PREP = r"D:\Pi\data\prepared"
OUT = r"D:\Pi\runs\griddecode_diag"


def train_arm(res, n_slots, xtr, xva, dev, steps, batch, seed=0):
    args = SimpleNamespace(kind="a2cb", res=res, n_slots=n_slots, width=192, coord_bands=12,
                           max_freq=16.0, shape_in_ch=2, use_edge=True, mask_thr=0.06,
                           shape_source="lumnorm", color_in_ch=3, k_min=4,
                           obj_weight=15.0, grad_lambda=1.0, rate_lambda=0.002, batch=batch)
    set_seed(seed)
    model, cfgd = build_model(args); model = model.to(dev)
    bg_t = torch.from_numpy(background_map(res)).permute(2, 0, 1)[None].to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    n = len(xtr); step = 0; t0 = time.time(); acc = 0.0; nn = 0
    model.train()
    while step < steps:
        perm = torch.randperm(n)
        for b0 in range(0, n - batch + 1, batch):
            if step >= steps: break
            xb = xtr[perm[b0:b0 + batch]].to(dev)
            loss, info = batch_loss(model, xb, args, bg_t, None, dev)
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
            step += 1; acc += float(loss.item()); nn += 1
            if step % 500 == 0:
                print(f"  [slots={n_slots}] step {step}/{steps} loss {acc/nn:.4f} "
                      f"iou {info.get('mask_iou',0):.3f} {step/(time.time()-t0):.2f} it/s", flush=True)
                acc = 0.0; nn = 0
    model.eval()
    return model, cfgd


@torch.no_grad()
def recon(model, X):
    out = []
    for i in range(0, X.shape[0], 8):
        out.append(model.decode(model.encode(X[i:i + 8])).float())
    return torch.cat(out, 0).clamp(0, 1)


def eval_arm(model, res, dev):
    va = np.load(f"{PREP}\\mo2_{res}_val_imgs.npy")[:40]
    Xv = torch.from_numpy(va).permute(0, 3, 1, 2).float().to(dev) / 255.
    R = recon(model, Xv)
    p = psnr_t(R, Xv); hf = hf_ratio(R, Xv)
    judge = SceneJudge(res=res)
    seen = np.load(f"{PREP}\\mo2_{res}_test_seen_imgs.npy"); seen_lab = np.load(f"{PREP}\\mo2_{res}_test_seen_labels.npy")
    ho = np.load(f"{PREP}\\mo2_{res}_test_heldout_imgs.npy"); ho_lab = np.load(f"{PREP}\\mo2_{res}_test_heldout_labels.npy")
    which = np.load(f"{PREP}\\mo2_{res}_test_heldout_which.npy")
    Rs = recon(model, torch.from_numpy(seen).permute(0, 3, 1, 2).float().to(dev) / 255.).permute(0, 2, 3, 1).cpu().numpy()
    Rh = recon(model, torch.from_numpy(ho).permute(0, 3, 1, 2).float().to(dev) / 255.).permute(0, 2, 3, 1).cpu().numpy()
    g1 = float(judge.score(Rs, seen_lab)["both_acc"])
    sch = judge.score(Rh, ho_lab); g2 = float(sch["both_acc"]); pr = sch["preds"]
    sh = nn = 0
    for i in range(len(ho_lab)):
        j = int(which[i])
        ts, ps = (int(ho_lab[i][1]), int(pr["left_shape"][i])) if j == 0 else (int(ho_lab[i][3]), int(pr["right_shape"][i]))
        sh += int(ps == ts); nn += 1
    return dict(recon_psnr=p, hf=hf, G1=g1, G2=g2, cnt_shape=sh / nn)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", type=int, default=256)
    ap.add_argument("--slots", nargs="+", type=int, default=[32, 48, 64])
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--batch", type=int, default=12)
    args = ap.parse_args()
    dev = device()
    xtr = load_imgs(PREP, f"mo2_{args.res}", "train")
    xva = load_imgs(PREP, f"mo2_{args.res}", "val")
    print(f"train {tuple(xtr.shape)} val {tuple(xva.shape)} res={args.res}", flush=True)
    import os; os.makedirs(r"D:\Pi\runs\pi_transfer_diag", exist_ok=True)
    rows = []
    print(f"{'n_slots':>7} {'recon':>7} {'HFerr':>6} {'G1':>6} {'G2':>6} {'cnt_shape':>9}")
    for N in args.slots:
        t0 = time.time()
        model, cfgd = train_arm(args.res, N, xtr, xva, dev, args.steps, args.batch)
        ev = eval_arm(model, args.res, dev)
        ev["n_slots"] = N; ev["params_M"] = sum(p.numel() for p in model.parameters()) / 1e6
        rows.append(ev)
        print(f"{N:>7} {ev['recon_psnr']:7.2f} {ev['hf']:6.3f} {ev['G1']:6.3f} {ev['G2']:6.3f} {ev['cnt_shape']:9.3f}  "
              f"({time.time()-t0:.0f}s, {ev['params_M']:.2f}M)", flush=True)
        # 保存 ckpt
        ckpt = r"D:\Pi\runs\pi_transfer_diag" + f"\\a2cb_{args.res}_s{N}\\a2cb_ae.pt"
        os.makedirs(os.path.dirname(ckpt), exist_ok=True)
        torch.save({"model": model.state_dict(), "cfg": cfgd,
                    "kind": "a2cb", "shape_source": "lumnorm", "step": args.steps}, ckpt)
        del model; torch.cuda.empty_cache()
    json.dump(rows, open(f"{OUT}\\a2cb_slot_sweep_{args.res}.json", "w"), ensure_ascii=False, indent=2)
    print(f"\nsaved {OUT}\\a2cb_slot_sweep_{args.res}.json")


if __name__ == "__main__":
    main()
