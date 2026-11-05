"""v0.5 汇总图：数据扩容（3000 张）验证朝向/尺寸 + 部分条件与求交。

产出两张：
  runs/report_v05_step1.png   —— 第一步：扩到 3000 张，朝向/尺寸是否稳住
  runs/report_v05_step2.png   —— 第二步：部分条件训练 + 求交/组合
"""

import json
import os
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, r"D:\Pi")
from pi.data.shapes3d import SHAPE_NAMES  # noqa: E402

FONT = r"C:\Windows\Fonts\msyh.ttc"
W = 1220
PAD = 12
BG = (18, 18, 20)
FG = (235, 235, 235)
ACCENT = (120, 200, 255)
GREEN = (140, 230, 140)
GREY = (155, 155, 160)

FULL = r"D:\Pi\runs\eval\gen_3000_full"
PART = r"D:\Pi\runs\eval\gen_3000_partial"
CTRL = r"D:\Pi\runs\eval\control_full_model_partial_prompts"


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


def text_block(title=None, lines=None, sub=None, width=W):
    lines = lines or []
    parts = []
    if title:
        parts.append((title, ACCENT, 21))
    if sub:
        parts.append((sub, GREY, 15))
    parts += lines
    heights = []
    for t, c, s in parts:
        f = font(s)
        bb = f.getbbox(t)
        heights.append(bb[3] - bb[1] + 10)
    im = Image.new("RGB", (width, 12 + sum(heights) + 6), BG)
    d = ImageDraw.Draw(im)
    y = 8
    for (t, c, s), h in zip(parts, heights):
        d.text((16, y), t, font=font(s), fill=c); y += h
    return im


def label_row(imgs, max_h, width=W):
    imgs = [im for im in imgs if im is not None]
    out = []
    for im in imgs:
        if im.height > max_h:
            im = im.resize((int(im.width * max_h / im.height), max_h), Image.LANCZOS)
        out.append(im)
    total = sum(i.width for i in out) + PAD * (len(out) + 1)
    if total > width:  # 宽度也压一下
        k = (width - PAD * (len(out) + 1)) / sum(i.width for i in out)
        out = [i.resize((max(1, int(i.width * k)), max(1, int(i.height * k))), Image.LANCZOS)
               for i in out]
    hmax = max(i.height for i in out)
    w = sum(i.width for i in out) + PAD * (len(out) + 1)
    canvas = Image.new("RGB", (max(width, w), hmax + 2 * PAD), BG)
    x = PAD
    for i in out:
        canvas.paste(i, (x, PAD)); x += i.width + PAD
    return canvas


def stack(rows, out):
    rows = [r for r in rows if r is not None]
    width = max(r.width for r in rows)
    total = sum(r.height for r in rows)
    canvas = Image.new("RGB", (width, total), BG)
    y = 0
    for r in rows:
        canvas.paste(r, (0, y)); y += r.height
    canvas.save(out)
    print("saved", out, canvas.size)


def read_factors(path):
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def quantitative_table(fj):
    rows = []
    res = fj.get("results", [])
    if isinstance(res, dict):
        res = [dict(v, factor=k) for k, v in res.items()]
    for it in res:
        fac = it.get("factor")
        if not fac:
            continue
        name = fac
        sh = it.get("shape")
        if sh is not None:
            name = f"{fac}/{SHAPE_NAMES[sh]}"
        acc = it.get("reference_nn", {}).get("accuracy")
        sp = it.get("profile", {}).get("spearman_vs_real")
        nd = it.get("prompt_distinct")
        rows.append((name, acc, sp, nd))
    return rows


def build_step1():
    rows = []
    rows.append(text_block(lines=[("v0.5 · 第一步：数据扩到 3000 张，朝向 / 尺寸是否稳住", FG, 28)]))
    rows.append(text_block(lines=[
        ("· 模型 / 超参 / loss 全不变，只改数据量（800 → 3000），并修掉 4 个数据·文本 bug。", GREEN, 16),
        ("· 朝向/尺寸用【参考近邻判级 + 剖面单调性】客观量化（docs/08），不再靠肉眼。", GREY, 15),
    ]))

    p = r"D:\Pi\runs\tokenizer_3000\recon_grid.png"
    if os.path.exists(p):
        rows.append(text_block(title="① T-Func 重建（真实留出验证集）",
                               sub="PSNR@K=32 = 24.5 dB。旧报告 27.3 dB 是在训练图上算的（val 泄漏），修好后更低但诚实。",
                               lines=[]))
        rows.append(label_row([up(load(p), 3)], 300))

    p = os.path.join(FULL, "samples.png")
    if os.path.exists(p):
        rows.append(text_block(title="② 文本条件生成", sub="6 个任意组合 prompt；场景结构、配色、物体均正确。"))
        rows.append(label_row([up(load(p), 2)], 180))

    p = os.path.join(FULL, "cond_orientation.png")
    if os.path.exists(p):
        rows.append(text_block(title="③ 只改「朝向」：rot0 … rot14（15 档）",
                               sub="v0.4 朝向根本没进文本（小数→<unk>），从未真正测过。修好后 cube/cylinder/sphere=1.00、capsule=0.93，剖面 Spearman 0.96–0.99。"))
        rows.append(label_row([load(p)], 100))
    p = os.path.join(FULL, "factor_orientation_shapecube.png")
    if os.path.exists(p):
        rows.append(label_row([load(p, 300)], 560))

    p = os.path.join(FULL, "cond_scale.png")
    if os.path.exists(p):
        rows.append(text_block(title="④ 只改「尺寸」：8 档（capsule，最明显）",
                               sub="逐档准确率 cube/cylinder/sphere=1.00、capsule=0.88；剖面 Spearman 全=1.00。"))
        rows.append(label_row([load(p)], 110))

    imgs = [load(os.path.join(FULL, n)) for n in
            ("cond_object_hue.png", "cond_shape.png", "cond_floor_hue.png", "cond_wall_hue.png")
            if os.path.exists(os.path.join(FULL, n))]
    if imgs:
        rows.append(text_block(title="⑤ 其余因子单因子扫描：物体色 / 形状 / 地面色 / 墙面色", sub="各 10/4/10/10 档，全部跟随。"))
        rows.append(label_row(imgs, 110))

    tab = quantitative_table(read_factors(os.path.join(FULL, "factors.json")))
    lines = []
    if tab:
        for name, acc, sp, nd in tab:
            sps = f"{sp:.3f}" if isinstance(sp, (int, float)) else "-"
            lines.append((f"{name:24s} nn_acc={acc:.3f}   profile_spearman={sps}   prompt_distinct={nd}", FG, 14))
    else:
        lines.append(("（factors.json 未找到）", GREY, 14))
    rows.append(text_block(title="⑥ 定量：每因子参考近邻判级准确率（3 个种子）", lines=lines))

    stack(rows, r"D:\Pi\runs\report_v05_step1.png")


def build_step2():
    rows = []
    rows.append(text_block(lines=[("v0.5 · 第二步：部分条件训练（每步随机省略 30% 因子词）", FG, 28)]))
    rows.append(text_block(lines=[
        ("训练：同一张图每一步随机丢掉约 30% 的因子词；10% 整条文本替换为 a shape（训练 CFG 无条件分支）。", GREEN, 16),
        ("目的：让『只给部分约束』也合法 —— 这是『文本 = 求交算子』的前提，而不是把缺的因子猜成唯一答案。", GREY, 15),
        ("验收：① 指定因子被满足；② 未指定因子保持多样性。二者同时成立才算『选取子流形』。", GREY, 15),
    ]))

    names = [("partial_only_object_color.png", "只给物体颜色"),
             ("partial_only_floor_color.png", "只给地面颜色"),
             ("partial_only_wall_color.png", "只给墙面色"),
             ("partial_only_shape.png", "只给形状"),
             ("partial_only_scale.png", "只给尺寸"),
             ("partial_only_orientation.png", "只给朝向"),
             ("partial_obj_plus_shape.png", "给物体色+形状"),
             ("partial_floor_plus_wall.png", "给地面色+墙面色")]
    any_img = False
    for fn, cap in names:
        p = os.path.join(PART, fn)
        if os.path.exists(p):
            any_img = True
            rows.append(text_block(title=f"· {cap}", sub="同一个 prompt 换 6 个种子；未指定因子应当各不相同。"))
            rows.append(label_row([load(p)], 110))
    if not any_img:
        rows.append(text_block(title="（部分条件图尚未生成）"))

    p = os.path.join(PART, "diversity_full.png")
    p2 = os.path.join(PART, "diversity_partial.png")
    if os.path.exists(p) and os.path.exists(p2):
        rows.append(text_block(title="多样性对照：同样 6 个种子，全条件 vs 部分条件",
                               sub="全条件几乎唯一答案（多样性低）；部分条件打开其余因子（多样性高）。"))
        rows.append(label_row([load(p), load(p2)], 110))

    comp = sorted(fn for fn in (os.listdir(PART) if os.path.isdir(PART) else [])
                  if fn.startswith("compose_") and fn.endswith(".png"))
    if comp:
        rows.append(text_block(title="求交 / 组合：v = v_null + w*sum(v_ci - v_null)",
                               sub="每组 = [仅 c1, 仅 c2, c1&c2]；c1/c2 各只带一个颜色约束，求交应同时满足。"))
        for fn in comp:
            rows.append(text_block(lines=[(fn.replace("compose_", "· ").replace(".png", ""), FG, 14)]))
            rows.append(label_row([load(os.path.join(PART, fn), 1050)], 110))

    pj = os.path.join(PART, "partial_compose.json")
    lines = []
    if os.path.exists(pj):
        with open(pj, encoding="utf-8") as f:
            j = json.load(f)
        dv = j.get("diversity_control", {})
        if dv:
            lines.append((f"多样性 partial/full = {dv.get('ratio_partial_over_full', float('nan')):.2f}x", GREEN, 16))
        pa = [r.get("specified_mean") for r in j.get("partial", {}).values() if r.get("specified_mean") is not None]
        if pa:
            lines.append((f"部分条件：指定颜色因子平均准确率 = {np.mean(pa):.3f}", GREEN, 16))
        cb = [r.get("inter_mean") for r in j.get("compose", {}).values() if r.get("inter_mean") is not None]
        if cb:
            lines.append((f"求交：指定颜色因子平均准确率 = {np.mean(cb):.3f}", GREEN, 16))
        for name, r in j.get("compose", {}).items():
            if "acc_intersection" in r:
                lines.append((f"   {name:28s} 求交 acc={r['acc_intersection']}", FG, 13))
    else:
        lines.append(("（partial_compose.json 未找到）", GREY, 14))
    rows.append(text_block(title="定量汇总", lines=lines))

    # 对照：全条件模型喂同样的部分 prompt
    cj = os.path.join(CTRL, "partial_compose.json")
    if os.path.exists(cj) and os.path.exists(pj):
        with open(pj, encoding="utf-8") as f:
            jb = json.load(f)
        with open(cj, encoding="utf-8") as f:
            ja = json.load(f)

        def summary(j):
            dv = j.get("diversity_control", {}).get("ratio_partial_over_full", float("nan"))
            pa = [r.get("specified_mean") for r in j.get("partial", {}).values()
                  if r.get("specified_mean") is not None]
            cb = [r.get("inter_mean") for r in j.get("compose", {}).values()
                  if r.get("inter_mean") is not None]
            return dv, (np.mean(pa) if pa else float("nan")), (np.mean(cb) if cb else float("nan"))

        dva, pa_a, cb_a = summary(ja)
        dvb, pa_b, cb_b = summary(jb)
        rows.append(text_block(
            title="关键对照：加不加『部分条件训练』（两个模型仅 omit_prob 不同）",
            sub="全条件模型从未见过『只给部分因子』的 prompt；给它同样的部分 prompt 做同样测试。",
            lines=[
                (f"{'指标':32s}{'v0.5a 全条件':>14s}{'v0.5b 部分条件':>16s}", ACCENT, 15),
                (f"{'多样性 partial/full':32s}{dva:>13.1f}x{dvb:>15.1f}x", FG, 14),
                (f"{'部分条件 指定颜色准确率':32s}{pa_a:>14.3f}{pa_b:>16.3f}", FG, 14),
                (f"{'求交 指定颜色准确率':32s}{cb_a:>14.3f}{cb_b:>16.3f}", FG, 14),
                ("→ 求交能力几乎完全来自部分条件训练：0.17（≈随机）→ 0.94。", GREEN, 15),
            ]))

    stack(rows, r"D:\Pi\runs\report_v05_step2.png")


if __name__ == "__main__":
    build_step1()
    build_step2()
