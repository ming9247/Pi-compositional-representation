"""① 数据量归因汇总图：把「文本修复」与「数据量」两轴分开。

产出 runs/report_attribution.png：
  上：三格对比表（旧文本800 / 修复文本800 / 修复文本3000）
  下：orientation 的判级网格对比（旧=prompt 退化，新=可控）
"""
import json
import os
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, r"D:\Pi")
from pi.data.shapes3d import SHAPE_NAMES  # noqa: E402

FONT = r"C:\Windows\Fonts\msyh.ttc"
W = 1240
PAD = 12
BG = (18, 18, 20)
FG = (235, 235, 235)
ACCENT = (120, 200, 255)
GREEN = (140, 230, 140)
RED = (240, 140, 140)
GREY = (155, 155, 160)

ATTR = r"D:\Pi\runs\attribution\attribution_summary.json"
EV = r"D:\Pi\runs\eval"


def font(sz):
    try:
        return ImageFont.truetype(FONT, sz)
    except Exception:
        return ImageFont.load_default()


def text_block(title=None, lines=None, sub=None, width=W):
    lines = lines or []
    parts = []
    if title:
        parts.append((title, ACCENT, 21))
    if sub:
        parts.append((sub, GREY, 14))
    parts += lines
    heights = []
    for t, c, s in parts:
        bb = font(s).getbbox(t)
        heights.append(bb[3] - bb[1] + 10)
    im = Image.new("RGB", (width, 12 + sum(heights) + 6), BG)
    d = ImageDraw.Draw(im)
    y = 8
    for (t, c, s), h in zip(parts, heights):
        d.text((16, y), t, font=font(s), fill=c); y += h
    return im


def load(p, w=None):
    im = Image.open(p).convert("RGB")
    if w:
        im = im.resize((w, int(im.height * w / im.width)), Image.LANCZOS)
    return im


def row_of(imgs, max_h, width=W):
    imgs = [i for i in imgs if i is not None]
    out = []
    for im in imgs:
        if im.height > max_h:
            im = im.resize((int(im.width * max_h / im.height), max_h), Image.LANCZOS)
        out.append(im)
    tot = sum(i.width for i in out) + PAD * (len(out) + 1)
    if tot > width:
        k = (width - PAD * (len(out) + 1)) / sum(i.width for i in out)
        out = [i.resize((max(1, int(i.width * k)), max(1, int(i.height * k))), Image.LANCZOS) for i in out]
    h = max(i.height for i in out)
    c = Image.new("RGB", (max(width, tot), h + 2 * PAD), BG)
    x = PAD
    for i in out:
        c.paste(i, (x, PAD)); x += i.width + PAD
    return c


def stack(rows, out):
    rows = [r for r in rows if r is not None]
    Wd = max(r.width for r in rows)
    Ht = sum(r.height for r in rows)
    c = Image.new("RGB", (Wd, Ht), BG)
    y = 0
    for r in rows:
        c.paste(r, (0, y)); y += r.height
    c.save(out); print("saved", out, c.size)


def mean_of(frame, prefix):
    vals = [v["nn_acc"] for k, v in frame.items() if k.startswith(prefix)]
    return float(np.mean(vals)) if vals else float("nan")


def main():
    with open(ATTR, encoding="utf-8") as f:
        j = json.load(f)
    fr = j["frames"]
    o = fr["gen_800_old"]; f8 = fr["gen_800f"]; f3 = fr["gen_3000_full"]

    rows = []
    rows.append(text_block(lines=[("① 干净数据量归因：文本修复 vs 数据量", FG, 28)]))
    rows.append(text_block(lines=[
        ("两轴：A 文本修复 = 旧800 → 修复800（同 800 张）；B 数据量 = 修复800 → 修复3000（同修复文本）", GREEN, 15),
        ("评估：docs/08 参考近邻判级（只改一个词、其余=base、3 种子、60 步、cfg3.0）。三个 ckpt 同协议。", GREY, 14),
    ]))

    hdr = f"{'因子':<22}{'旧文本·800':>12}{'修复文本·800':>14}{'修复文本·3000':>14}"
    lines = [(hdr, ACCENT, 15)]
    for label, pre in (("orientation(4形状均值)", "orientation"),
                       ("scale(4形状均值)", "scale")):
        a = mean_of(o, pre); b = mean_of(f8, pre); c = mean_of(f3, pre)
        lines.append((f"{label:<22}{a:>12.3f}{b:>14.3f}{c:>14.3f}", FG, 15))
    for k in ("shape", "floor_hue", "wall_hue", "object_hue"):
        a = o[k]["nn_acc"]; b = f8[k]["nn_acc"]; c = f3[k]["nn_acc"]
        nm = {"shape": "shape", "floor_hue": "floor_hue", "wall_hue": "wall_hue", "object_hue": "object_hue"}[k]
        lines.append((f"{nm:<22}{a:>12.3f}{b:>14.3f}{c:>14.3f}", FG, 15))
    rows.append(text_block(title="定量主表（nn_acc）", lines=lines))

    rows.append(text_block(lines=[
        ("→ 朝向 0.133 → 0.98：几乎 100% 来自「文本修复」（旧文本 15 档朝向只编码出 2 种 token，prompt 退化）。", GREEN, 16),
        ("→ 数据量 800→3000：朝向 / 尺寸 / 形状 / 三色 的判级几乎不变（±0.03 属 3 种子噪声）。", GREEN, 16),
        ("→ 结论：文本修好后，800 张已足够让 6 个因子可控；800→3000 对『单因子可控性』贡献≈0。", ACCENT, 16),
        ("   注意口径：这是『其他因子已知』的条件判级；不等于生成质量/多样性/组合泛化也已饱和。", GREY, 14),
    ]))

    rows.append(text_block(title="visual：只改「朝向」的判级网格（cube）",
                           sub="左=旧800（朝向 prompt 退化，15 档几乎同图） / 中=修复800 / 右=修复3000"))
    imgs = [load(os.path.join(EV, "gen_800", "factor_orientation_shapecube.png"), 300),
            load(os.path.join(EV, "gen_800f", "factor_orientation_shapecube.png"), 300),
            load(os.path.join(EV, "gen_3000_full", "factor_orientation_shapecube.png"), 300)]
    rows.append(row_of(imgs, 560))

    stack(rows, r"D:\Pi\runs\report_attribution.png")


if __name__ == "__main__":
    main()
