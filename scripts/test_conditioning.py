"""Text-conditioning test：只改一个因子词，看生成图是否跟随。

这是"文本 = 函数空间上的算子"的最小可验证证据（定性版）。
定量版见 `scripts/eval_factors.py`（参考近邻判级 + 剖面单调性）。

v0.5 变更
---------
· 朝向改用 `rot0..rot14` 离散 token（旧写法 `facing -17.1 degrees` 会变 <unk>，
  朝向信息压根没进文本 → v0.4 的"朝向未验证"其实是"信号没进模型"）
· 新增 朝向 / 尺寸 两条单因子扫描（本轮重点要看的两个因子）
"""

import argparse
import os
import random
import sys

import numpy as np
import torch

sys.path.insert(0, r"D:\Pi")
from pi.data.shapes3d import HUE_NAMES, SHAPE_NAMES, SIZE_NAMES, render_text
from pi.utils.common import device
from scripts.sample import decode, load_models, sample, save_grid

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", type=str, default=r"D:\Pi\runs\gen\gen.pt")
ap.add_argument("--tokenizer", type=str, default=r"D:\Pi\runs\tokenizer\tokenizer.pt")
ap.add_argument("--outdir", type=str, default=r"D:\Pi\runs\gen")
ap.add_argument("--steps", type=int, default=60)
ap.add_argument("--cfg", type=float, default=3.0)
args_cli = ap.parse_args()

os.makedirs(args_cli.outdir, exist_ok=True)

random.seed(0)
np.random.seed(0)
torch.manual_seed(0)

dev = device()
tok, model, vocab, mu_s, sd_s, dcfg = load_models(args_cli.ckpt, args_cli.tokenizer, dev)


def prompt(**kw):
    """用固定 base 配置 + 覆盖若干因子，生成完整文本（朝向自动用 rot token）。"""
    base = dict(floor_hue=3, wall_hue=5, object_hue=2, scale=4, shape=1, orientation=7)
    base.update(kw)
    return render_text(base, 0.0, None)


def run_sweep(prompts, out_name, seed):
    z = sample(model, vocab, prompts, mu_s, sd_s, dev, steps=args_cli.steps,
               cfg_scale=args_cli.cfg, seed=seed)
    imgs = decode(tok, z, 64).permute(0, 2, 3, 1).cpu().numpy()
    save_grid([imgs[i] for i in range(len(prompts))],
              os.path.join(args_cli.outdir, out_name))
    return z


# 1) 物体颜色
run_sweep([prompt(object_hue=i) for i in range(10)], "cond_object_hue.png", seed=3)
# 2) 形状
run_sweep([prompt(shape=i, object_hue=0, scale=6) for i in range(4)], "cond_shape.png", seed=4)
# 3) 地面颜色
run_sweep([prompt(floor_hue=i) for i in range(10)], "cond_floor_hue.png", seed=5)
# 4) 墙面颜色
run_sweep([prompt(wall_hue=i) for i in range(10)], "cond_wall_hue.png", seed=6)
# 5) 尺寸（8 档）
run_sweep([prompt(scale=i, shape=3) for i in range(8)], "cond_scale.png", seed=7)
# 6) 朝向（15 档）—— 本轮重点
run_sweep([prompt(orientation=i, shape=0, object_hue=0) for i in range(15)],
          "cond_orientation.png", seed=8)

# 7) 定量：文本效应 vs 种子效应
p_a = prompt(object_hue=0, shape=0)
p_b = prompt(object_hue=3, shape=1, floor_hue=2, wall_hue=0)
z_a1 = sample(model, vocab, [p_a], mu_s, sd_s, dev, steps=args_cli.steps, cfg_scale=args_cli.cfg, seed=17)
z_a2 = sample(model, vocab, [p_a], mu_s, sd_s, dev, steps=args_cli.steps, cfg_scale=args_cli.cfg, seed=18)
z_b1 = sample(model, vocab, [p_b], mu_s, sd_s, dev, steps=args_cli.steps, cfg_scale=args_cli.cfg, seed=17)
d_same = (z_a1 - z_a2).abs().mean().item()
d_diff = (z_a1 - z_b1).abs().mean().item()
print(f"same text / diff seed : |dz| = {d_same:.4f}")
print(f"same seed / diff text : |dz| = {d_diff:.4f}")
print(f"ratio = {d_diff / max(d_same, 1e-9):.2f}   (>1.5 means text really matters)")
