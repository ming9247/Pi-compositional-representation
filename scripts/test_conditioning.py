"""Text-conditioning test: change only one factor, check the generated image follows.

This is the minimal verifiable evidence for "text = operator on function space".
"""

import argparse
import os
import random
import sys

import numpy as np
import torch

sys.path.insert(0, r"D:\Pi")
from pi.data.shapes3d import HUE_NAMES, SHAPE_NAMES
from pi.utils.common import device
from scripts.sample import decode, load_models, sample, save_grid

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", type=str, default=r"D:\Pi\runs\gen\gen.pt")
ap.add_argument("--tokenizer", type=str, default=r"D:\Pi\runs\tokenizer\tokenizer.pt")
ap.add_argument("--outdir", type=str, default=r"D:\Pi\runs\gen")
args_cli = ap.parse_args()

os.makedirs(args_cli.outdir, exist_ok=True)

random.seed(0)
np.random.seed(0)
torch.manual_seed(0)

dev = device()
tok, model, vocab, mu_s, sd_s, dcfg = load_models(args_cli.ckpt, args_cli.tokenizer, dev)

# 1) vary object colour only
prompts = [f"a medium {c} cube on a blue floor in front of a gray wall, facing 0 degrees"
           for c in HUE_NAMES]
z = sample(model, vocab, prompts, mu_s, sd_s, dev, steps=60, cfg_scale=3.0, seed=3)
imgs = decode(tok, z, 64).permute(0, 2, 3, 1).cpu().numpy()
save_grid([imgs[i] for i in range(len(prompts))],
          os.path.join(args_cli.outdir, "cond_object_hue.png"))

# 2) vary shape only
prompts2 = [f"a large red {s} on a green floor in front of a orange wall, facing 0 degrees"
            for s in SHAPE_NAMES]
z2 = sample(model, vocab, prompts2, mu_s, sd_s, dev, steps=60, cfg_scale=3.0, seed=4)
imgs2 = decode(tok, z2, 64).permute(0, 2, 3, 1).cpu().numpy()
save_grid([imgs2[i] for i in range(len(prompts2))],
          os.path.join(args_cli.outdir, "cond_shape.png"))

# 3) vary floor colour only
prompts3 = [f"a medium cyan sphere on a {c} floor in front of a gray wall, facing 0 degrees"
            for c in HUE_NAMES]
z3 = sample(model, vocab, prompts3, mu_s, sd_s, dev, steps=60, cfg_scale=3.0, seed=5)
imgs3 = decode(tok, z3, 64).permute(0, 2, 3, 1).cpu().numpy()
save_grid([imgs3[i] for i in range(len(prompts3))],
          os.path.join(args_cli.outdir, "cond_floor_hue.png"))

# 4) quantitative: text effect vs seed effect
p_a = "a medium red cube on a blue floor in front of a gray wall, facing 0 degrees"
p_b = "a medium green sphere on a yellow floor in front of a red wall, facing 0 degrees"
z_a1 = sample(model, vocab, [p_a], mu_s, sd_s, dev, steps=60, cfg_scale=3.0, seed=7)
z_a2 = sample(model, vocab, [p_a], mu_s, sd_s, dev, steps=60, cfg_scale=3.0, seed=8)
z_b1 = sample(model, vocab, [p_b], mu_s, sd_s, dev, steps=60, cfg_scale=3.0, seed=7)
d_same = (z_a1 - z_a2).abs().mean().item()
d_diff = (z_a1 - z_b1).abs().mean().item()
print(f"same text / diff seed : |dz| = {d_same:.4f}")
print(f"same seed / diff text : |dz| = {d_diff:.4f}")
print(f"ratio = {d_diff / max(d_same, 1e-9):.2f}   (>1.5 means text really matters)")
