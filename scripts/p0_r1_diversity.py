"""P0 · R1′：多样性协议重算（零训练，约 10 min）。

目的（docs/24 §2.3）
--------------------
把“多样性坍塌”从“被判为架构瓶颈”里正式摘出，恢复 docs/09 §6.2 的正面结果为
主线证据。用已有的部分条件协议（部分 prompt 让其余因子自由）重算同 prompt
6 种子的 pix_div（全条件 vs 部分条件），并同时报告：
  (a) 真实 val 的**跨 prompt** pix_div（仅作参考；同 prompt 无真实图）；
  (b) 清晰度三方对比（生成 / tokenizer 重建 / 真实）。

判据（冻结）
------------
· 部分/全条件 pix_div ≥ 50× → 确认条件多样性来自文本自由度，“坍塌”判读撤回；
· 清晰度方面若 “生成 / 重建” ≥ 0.95 → “糊”归因 tokenizer 侧。

产出：runs/p0/r1_diversity.json + 修正数字表
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, r"D:\Pi")
from pi.data.shapes3d import ShapesConfig, ShapesSubset  # noqa: E402
from pi.eval import diversity as DV  # noqa: E402
from pi.models.func_tokenizer import FuncConfig, FuncTokenizer  # noqa: E402
from pi.utils.common import device, set_seed  # noqa: E402
from scripts.sample import decode, load_models, sample  # noqa: E402

# docs/09 §6.2 用过的全条件 / 部分条件 prompt
FULL_TEXT = "a medium yellow cylinder on a green floor in front of a cyan wall facing rot7"
PARTIAL_TEXT = "a yellow"


def grid_coords(n, dev):
    ys, xs = torch.meshgrid(
        torch.linspace(-1, 1, n, device=dev), torch.linspace(-1, 1, n, device=dev), indexing="ij")
    return torch.stack([xs, ys], dim=-1).reshape(-1, 2)


@torch.no_grad()
def gen_seeds(model, vocab, tok, text, mu_s, sd_s, dev, seeds, steps=60, cfg=3.0):
    """同一 prompt 多生成种子 → (S,64,64,3) float。"""
    out = []
    for s in seeds:
        z = sample(model, vocab, [text], mu_s, sd_s, dev, steps=steps, cfg_scale=cfg, seed=int(s))
        im = decode(tok, z, 64).permute(0, 2, 3, 1).float().cpu().numpy()
        out.append(im[0])
    return np.stack(out, 0)


@torch.no_grad()
def reconstruct_real(tok, imgs_uint8, dev, size=64, batch=64):
    X = torch.from_numpy(np.asarray(imgs_uint8)).permute(0, 3, 1, 2).float().div(255.0)
    g = grid_coords(size, dev)[None]
    outs = []
    for s in range(0, len(X), batch):
        xb = X[s:s + batch].to(dev)
        mu, sigma, h, gate = tok.encode(xb)
        gg = g.expand(xb.shape[0], -1, -1)
        rgb, _ = tok.decode((mu, sigma, h), gg)
        outs.append(rgb.clamp(0, 1).reshape(-1, size, size, 3).cpu())
    return torch.cat(outs, 0).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--full_ckpt", type=str, default=r"D:\Pi\runs\gen_3000_full\gen.pt")
    ap.add_argument("--partial_ckpt", type=str, default=r"D:\Pi\runs\gen_3000_partial\gen.pt")
    ap.add_argument("--tokenizer", type=str, default=r"D:\Pi\runs\tokenizer_3000\tokenizer.pt")
    ap.add_argument("--outdir", type=str, default=r"D:\Pi\runs\p0")
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--ds_seed", type=int, default=0)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4, 5])
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--cfg", type=float, default=3.0)
    ap.add_argument("--baseline_json", type=str,
                    default=r"D:\Pi\runs\eval\gen_3000_partial\partial_compose.json")
    args = ap.parse_args()

    set_seed(0)
    dev = device()
    os.makedirs(args.outdir, exist_ok=True)
    print(f"device = {dev}")

    # 真实 val（60 张）：清晰度 / 跨 prompt pix_div 参考
    cfg_ds = ShapesConfig(subset_size=args.n, seed=args.ds_seed)
    ds_va = ShapesSubset(cfg_ds, train=False, split="val")
    real = ds_va.imgs.astype(np.float32) / 255.0
    sharp_real = float(DV.sharpness(real)["mean"])
    pixdiv_real = float(DV.pairwise_diversity(real, "l1")["mean"])   # 跨 prompt 参考
    print(f"real val: n={len(real)} sharp={sharp_real:.3f} pix_div(cross-prompt)={pixdiv_real:.3f}")

    # tokenizer 重建（清晰度参照）
    tck = torch.load(args.tokenizer, map_location="cpu", weights_only=False)
    fcfg = FuncConfig(**tck["cfg"])
    tok = FuncTokenizer(fcfg).to(dev)
    tok.load_state_dict(tck["model"])
    tok.eval()
    rt_real = reconstruct_real(tok, ds_va.imgs, dev, 64)
    sharp_recon = float(DV.sharpness(rt_real)["mean"])
    print(f"tokenizer recon: sharp={sharp_recon:.3f}")

    results = {}

    def run_arm(tag, ckpt):
        tok2, model, vocab, mu_s, sd_s, dcfg = load_models(ckpt, args.tokenizer, dev)
        imgs_full = gen_seeds(model, vocab, tok2, FULL_TEXT, mu_s, sd_s, dev,
                              args.seeds, args.steps, args.cfg)
        imgs_part = gen_seeds(model, vocab, tok2, PARTIAL_TEXT, mu_s, sd_s, dev,
                              args.seeds, args.steps, args.cfg)
        pd_full = float(DV.pairwise_diversity(imgs_full, "l1")["mean"])
        pd_part = float(DV.pairwise_diversity(imgs_part, "l1")["mean"])
        sh_full = float(DV.sharpness(imgs_full)["mean"])
        sh_part = float(DV.sharpness(imgs_part)["mean"])
        results[tag] = {
            "ckpt": ckpt,
            "full_prompt": FULL_TEXT, "partial_prompt": PARTIAL_TEXT,
            "pix_div_full_prompt": pd_full,
            "pix_div_partial_prompt": pd_part,
            "ratio_partial_over_full": float(pd_part / max(pd_full, 1e-9)),
            "sharpness_full_prompt": sh_full,
            "sharpness_partial_prompt": sh_part,
        }
        print(f"[{tag}] pix_div full={pd_full:.3f} partial={pd_part:.3f} "
              f"ratio={pd_part/max(pd_full,1e-9):.1f}x  sharp full={sh_full:.2f} part={sh_part:.2f}")
        return imgs_full

    run_arm("gen_3000_partial", args.partial_ckpt)   # 主分析：部分条件模型
    run_arm("gen_3000_full", args.full_ckpt)         # 对照：全条件模型

    pm = results["gen_3000_partial"]
    ratio = pm["ratio_partial_over_full"]
    # 清晰度三方：生成（全条件模型 full prompt）/ 重建 / 真实
    sharp_gen = results["gen_3000_full"]["sharpness_full_prompt"]
    gen_over_recon = float(sharp_gen / max(sharp_recon, 1e-9))
    recon_over_real = float(sharp_recon / max(sharp_real, 1e-9))
    gen_over_real = float(sharp_gen / max(sharp_real, 1e-9))

    baseline = None
    if args.baseline_json and os.path.exists(args.baseline_json):
        try:
            with open(args.baseline_json, "r", encoding="utf-8") as f:
                bj = json.load(f)
            baseline = bj.get("diversity_control", {})
        except Exception as e:
            print("baseline json 读取失败", e)

    payload = {
        "meta": {
            "experiment": "R1' diversity protocol recompute",
            "full_ckpt": args.full_ckpt, "partial_ckpt": args.partial_ckpt,
            "tokenizer": args.tokenizer, "seeds": args.seeds, "steps": args.steps,
            "cfg_scale": args.cfg,
            "protocol": "partial-condition prompt (only object color) vs full-condition prompt; "
                        "same-prompt 6-seed pixel L1 x255; real val pix_div is cross-prompt reference only",
        },
        "arms": results,
        "real_val_reference": {
            "n": int(len(real)), "sharpness": sharp_real,
            "pix_div_cross_prompt": pixdiv_real,
            "note": "同 prompt 无真实图；真实 val pix_div 是跨 prompt 算的，仅作量级参考，不能当同 prompt 上界。",
        },
        "tokenizer_recon_reference": {"sharpness": sharp_recon},
        "sharpness_threeway": {
            "generated_full_prompt": sharp_gen,
            "tokenizer_recon": sharp_recon,
            "real_val": sharp_real,
            "gen_over_recon": gen_over_recon,
            "recon_over_real": recon_over_real,
            "gen_over_real": gen_over_real,
        },
        "criteria": {
            "pix_div_ratio_ge_50x": bool(ratio >= 50.0),
            "pix_div_ratio": ratio,
            "sharpness_gen_over_recon_ge_0.95": bool(gen_over_recon >= 0.95),
        },
        "verdict": {
            "collapse_retracted": bool(ratio >= 50.0),
            "blur_attributed_to": ("tokenizer" if gen_over_recon >= 0.95 else "generator/other"),
            "summary": (
                f"partial/full pix_div = {ratio:.1f}x "
                f"({'>=50x → 撤回坍塌判读' if ratio >= 50 else '<50x → 未达阈'}); "
                f"生成/重建 sharpness = {gen_over_recon:.3f} "
                f"({'>=0.95 → 糊归因 tokenizer' if gen_over_recon >= 0.95 else '<0.95 → 生成侧也糊'})"),
        },
        "published_baseline_from_partial_compose_json": baseline,
    }
    jpath = os.path.join(args.outdir, "r1_diversity.json")
    with open(jpath, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print("JSON ->", jpath)
    print("\n" + "=" * 64)
    print("【R1' 多样性协议重算】")
    print(f"  部分/全条件 pix_div = {ratio:.1f}x  (判据 >=50x: {ratio>=50})")
    print(f"  清晰度 生成={sharp_gen:.2f} 重建={sharp_recon:.2f} 真实={sharp_real:.2f} "
          f"生成/重建={gen_over_recon:.3f}")
    print("=" * 64)


if __name__ == "__main__":
    main()
