"""预览程序化合成数据集（只依赖 numpy / PIL，可在 torch 装好之前跑）。"""

import os
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, r"D:\Pi")
from pi.data.synthetic import make_dataset, render_image

os.makedirs(r"D:\Pi\runs", exist_ok=True)
out = r"D:\Pi\runs\synthetic_preview.png"

# 1) 随机样本
imgs, labels = make_dataset(64, seed=0, res=64)
rows = []
for i in range(8):
    rows.append(np.concatenate([imgs[i * 8 + j] for j in range(8)], axis=1))
grid = np.concatenate(rows, axis=0)
Image.fromarray(grid).save(out)
print("saved", out, grid.shape)

# 2) 单因子变化条：固定其它因子，只改物体颜色（物体色与地面色刻意不同，便于看清）
f = {"floor_hue": 0, "wall_hue": 8, "object_hue": 4, "scale": 4, "shape": 1, "orientation": 7}
row = []
for hue in range(10):
    f2 = dict(f); f2["object_hue"] = hue
    row.append((render_image(f2) * 255).astype(np.uint8))
Image.fromarray(np.concatenate(row, axis=1)).save(r"D:\Pi\runs\syn_factor_color.png")
print("saved color sweep")

# 3) 单因子变化条：形状
row = []
for s in range(4):
    f2 = dict(f); f2["shape"] = s
    row.append((render_image(f2) * 255).astype(np.uint8))
Image.fromarray(np.concatenate(row, axis=1)).save(r"D:\Pi\runs\syn_factor_shape.png")
print("saved shape sweep")

# 4) 朝向变化
row = []
for o in range(0, 15, 3):
    f2 = dict(f); f2["orientation"] = o
    row.append((render_image(f2) * 255).astype(np.uint8))
Image.fromarray(np.concatenate(row, axis=1)).save(r"D:\Pi\runs\syn_factor_orient.png")
print("saved orientation sweep")
