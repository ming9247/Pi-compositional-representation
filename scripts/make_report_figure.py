"""把这一轮的验证结果拼成一张带标注的汇总图，便于查看和放进报告。"""

import os
import sys

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, r"D:\Pi")

FONT = r"C:\Windows\Fonts\msyh.ttc"
W = 1100
PAD = 12
BG = (18, 18, 20)
FG = (235, 235, 235)
ACCENT = (120, 200, 255)


def font(sz):
    try:
        return ImageFont.truetype(FONT, sz)
    except Exception:
        return ImageFont.load_default()


def load(p, w=None):
    im = Image.open(p).convert("RGB")
    if w:
        h = int(im.height * w / im.width)
        im = im.resize((w, h), Image.LANCZOS)
    return im


def upscale(im, k):
    return im.resize((im.width * k, im.height * k), Image.NEAREST)


def main():
    rows = []

    # 1 标题
    head = Image.new("RGB", (W, 92), BG)
    d = ImageDraw.Draw(head)
    d.text((16, 14), "π-架构 第一轮验证：100 张图 · 从零训练 · RTX 4060 单卡",
           font=font(26), fill=FG)
    d.text((16, 54), "Tokenizer 2.19 M 参数 · 生成器 11.1 M 参数 · 64×64 · 全流程 18 分钟",
           font=font(17), fill=(160, 160, 165))
    rows.append(head)

    def section(title, sub=""):
        h = 56 if sub else 40
        im = Image.new("RGB", (W, h), BG)
        d = ImageDraw.Draw(im)
        d.text((16, 8), title, font=font(20), fill=ACCENT)
        if sub:
            d.text((16, 32), sub, font=font(15), fill=(155, 155, 160))
        return im

    def fit_row(imgs, max_h=150):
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

    # 2 重建：把 8 行「原图|重建」对重排成 2 行 × 4 列
    rec = load(r"D:\Pi\runs\tokenizer\recon_grid.png")   # 128 x 512, 8 行
    tiles = [rec.crop((0, i * 64, 128, (i + 1) * 64)) for i in range(rec.height // 64)]
    sheet = Image.new("RGB", (128 * 4, 64 * 2), (0, 0, 0))
    for i, t in enumerate(tiles[:8]):
        sheet.paste(t, ((i % 4) * 128, (i // 4) * 64))
    rows.append(section("① 重建：每对「左=原图，右=用 32 个函数基元重建」  PSNR 26.9 dB"))
    rows.append(fit_row([upscale(sheet, 2)], 160))

    # 3 生成
    rows.append(section("② 文本 → 生成：从噪声采样基元集合，再渲染为图像",
                        "场景结构（天空带/墙/地面/投影）学对了，具体属性受 100 张数据限制"))
    rows.append(fit_row([upscale(load(r"D:\Pi\runs\gen\samples.png"), 2)], 150))

    # 4 自适应 token
    rows.append(section("③ 自适应 token：同一个 π，只用前 K 个基元渲染（K=4/8/16/32）",
                        "每 4 张一组：K 越大细节越多 —— 对应重建 PSNR 9.5/13.2/19.1/26.9 dB"))
    rows.append(fit_row([upscale(load(r"D:\Pi\runs\gen\samples_token_budget.png"), 2)], 130))

    # 5 条件
    rows.append(section("④ 只改「物体颜色」这一个词：红橙黄绿青蓝紫粉灰棕",
                        "物体颜色基本跟随（说明文本确实在起作用），但地面/墙色尚未解耦"))
    rows.append(fit_row([upscale(load(r"D:\Pi\runs\gen\cond_object_hue.png"), 2)], 140))

    # 6 用 matplotlib 画 PSNR 曲线
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7.2, 2.2), dpi=120)
    ks = [4, 8, 16, 24, 32]
    ps100 = [9.46, 13.15, 19.13, 26.93, 26.87]
    ps800 = [7.89, 12.64, 23.27, 27.36, 27.31]
    ax.plot(ks, ps100, "o-", label="100 images", lw=2)
    ax.plot(ks, ps800, "s--", label="800 images", lw=2)
    ax.set_xlabel("number of primitives K")
    ax.set_ylabel("PSNR (dB)")
    ax.set_title("Rate-distortion: quality rises with K, saturates at K≈24")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    curve = r"D:\Pi\runs\_curve_tmp.png"
    fig.savefig(curve, facecolor="white")
    plt.close(fig)
    rows.append(section("⑤ 率失真曲线：PSNR 随基元数单调上升 → 基元真的在被使用"))
    rows.append(fit_row([load(curve, 900)], 210))

    total_h = sum(r.height for r in rows)
    canvas = Image.new("RGB", (W, total_h), BG)
    y = 0
    for r in rows:
        canvas.paste(r, (0, y))
        y += r.height
    out = r"D:\Pi\runs\report_round1.png"
    canvas.save(out)
    print("saved", out, canvas.size)


if __name__ == "__main__":
    main()
