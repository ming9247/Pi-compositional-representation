"""Second summary figure: 800-image run vs 100-image run."""

import os
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, r"D:\Pi")

FONT = r"C:\Windows\Fonts\msyh.ttc"
W = 1100
PAD = 12
BG = (18, 18, 20)
FG = (235, 235, 235)
ACCENT = (120, 200, 255)
GREEN = (140, 230, 140)


def font(sz):
    try:
        return ImageFont.truetype(FONT, sz)
    except Exception:
        return ImageFont.load_default()


def load(p, w=None):
    im = Image.open(p).convert("RGB")
    if w:
        im = im.resize((w, int(im.height * w / im.width)), Image.LANCZOS)
    return im


def up(im, k):
    return im.resize((im.width * k, im.height * k), Image.NEAREST)


def main():
    rows = []

    def block(im, h):
        return (im, h)

    head = Image.new("RGB", (W, 100), BG)
    d = ImageDraw.Draw(head)
    d.text((16, 14), "扩大数据量：100 → 800 张，其余设定完全不变",
           font=font(26), fill=FG)
    d.text((16, 52), "结论：瓶颈是数据量，不是架构。800 张时 4 个因子（地面色/物体色/形状/墙色）全部可控。",
           font=font(17), fill=GREEN)
    rows.append(head)

    def section(title, sub=""):
        h = 58 if sub else 40
        im = Image.new("RGB", (W, h), BG)
        dd = ImageDraw.Draw(im)
        dd.text((16, 8), title, font=font(20), fill=ACCENT)
        if sub:
            dd.text((16, 33), sub, font=font(15), fill=(155, 155, 160))
        return im

    def fit_row(imgs, max_h):
        out = []
        for im in imgs:
            if im.height > max_h:
                im = im.resize((int(im.width * max_h / im.height), max_h), Image.LANCZOS)
            out.append(im)
        w = sum(i.width for i in out) + PAD * (len(out) + 1)
        canvas = Image.new("RGB", (max(W, w), max_h + 2 * PAD), BG)
        x = PAD
        for i in out:
            canvas.paste(i, (x, PAD))
            x += i.width + PAD
        return canvas

    rows.append(section("① 生成：800 张训练（对比上一张图的 100 张）",
                        "场景更干净，墙/地面/物体的配色搭配明显更多样"))
    rows.append(fit_row([up(load(r"D:\Pi\runs\gen_800\samples.png"), 2)], 150))

    rows.append(section("② 只改「地面颜色」：红橙黄绿青蓝紫粉灰棕 → 地面颜色完整跟随 √",
                        "100 张时这个因子完全不动"))
    rows.append(fit_row([up(load(r"D:\Pi\runs\gen_800\cond_floor_hue.png"), 2)], 140))

    rows.append(section("③ 只改「物体颜色」→ 物体颜色完整跟随 √"))
    rows.append(fit_row([up(load(r"D:\Pi\runs\gen_800\cond_object_hue.png"), 2)], 140))

    rows.append(section("④ 只改「形状」：cube / sphere / cylinder / capsule",
                        "「large red X on a green floor in front of a orange wall」——形状+地面色+墙色同时正确 √"))
    rows.append(fit_row([up(load(r"D:\Pi\runs\gen_800\cond_shape.png"), 3)], 190))

    rows.append(section("⑤ 自适应 token（对**生成**的图做截断）：每 4 张一组 K=4/8/16/32",
                        "K=4 只剩大体色块，K=32 才出现清晰物体 —— 与重建曲线的结论一致"))
    rows.append(fit_row([up(load(r"D:\Pi\runs\gen_800\samples_token_budget.png"), 2)], 130))

    total = sum(r.height for r in rows)
    canvas = Image.new("RGB", (W, total), BG)
    y = 0
    for r in rows:
        canvas.paste(r, (0, y))
        y += r.height
    out = r"D:\Pi\runs\report_round1_800.png"
    canvas.save(out)
    print("saved", out, canvas.size)


if __name__ == "__main__":
    main()

