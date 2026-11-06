"""② A 类留出组合汇总图：G1/G2/H3 + 4 个留出组合的生成图。"""
import json, os, sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont
sys.path.insert(0, r"D:\Pi")

FONT = r"C:\Windows\Fonts\msyh.ttc"; W = 1320; PAD = 12
BG=(18,18,20); FG=(235,235,235); ACCENT=(120,200,255); GREEN=(140,230,140); RED=(240,140,140); GREY=(155,155,160)
HELD = r"D:\Pi\runs\heldout"

def font(sz):
    try: return ImageFont.truetype(FONT, sz)
    except Exception: return ImageFont.load_default()

def tblock(title=None, lines=None, sub=None, width=W):
    lines=lines or []; parts=[]
    if title: parts.append((title,ACCENT,21))
    if sub: parts.append((sub,GREY,14))
    parts+=lines; heights=[]
    for t,c,s in parts:
        bb=font(s).getbbox(t); heights.append(bb[3]-bb[1]+10)
    im=Image.new("RGB",(width,12+sum(heights)+6),BG); d=ImageDraw.Draw(im); y=8
    for (t,c,s),h in zip(parts,heights):
        d.text((16,y),t,font=font(s),fill=c); y+=h
    return im

def load(p,w=None):
    im=Image.open(p).convert("RGB")
    if w: im=im.resize((w,int(im.height*w/im.width)),Image.LANCZOS)
    return im

def stack(rows,out):
    rows=[r for r in rows if r is not None]; Wd=max(r.width for r in rows); Ht=sum(r.height for r in rows)
    c=Image.new("RGB",(Wd,Ht),BG); y=0
    for r in rows: c.paste(r,(0,y)); y+=r.height
    c.save(out); print("saved",out,c.size)

def main():
    j=json.load(open(os.path.join(HELD,"eval_full","heldout.json"),encoding="utf-8"))
    cmp=json.load(open(os.path.join(HELD,"compare.json"),encoding="utf-8"))
    rows=[]
    rows.append(tblock(lines=[("② A 类留出组合实验（(object_hue × shape)，10 组一张不进训练）",FG,27)]))
    rows.append(tblock(lines=[
        ("训练：38,400 平衡子集，零泄漏；1 个 tokenizer + 2 臂（omit=0 的 B0 等价 / omit=0.3 的 ours）。",GREEN,15),
        ("判级：参考真值近邻，object_hue 与 shape 同时判对=命中；10 种子/组合；60 步 cfg3.0。",GREY,14),
    ]))
    full=cmp["full"]; part=cmp["partial"]; h3=cmp["H3_delta_heldout"]
    lines=[("%-34s%14s%16s"%("指标","full(B0)","partial(ours)"),ACCENT,15),
           ("%-34s%14.3f%16.3f"%("G1 已见组合 (>90% 门槛)",full["seen"],part["seen"]),FG,15),
           ("%-34s%14.3f%16.3f"%("G2 留出组合 (10-50% 门槛)",full["heldout"],part["heldout"]),FG,15)]
    rows.append(tblock(title="定量", lines=lines))
    rows.append(tblock(lines=[
        (f"H3 效应 Δ = partial − full = {h3['obs']:+.4f}  95%CI [{h3['ci95_low']:+.4f}, {h3['ci95_high']:+.4f}]（配对 bootstrap，{h3['n_pairs']} 对）",FG,15),
        ("→ G1=1.000 通过；G2=1.000「太高」不通过；H3 无效应。",RED,16),
        ("→ 结构性原因：3D Shapes 六因子完全独立，学会每因子后「没见过的组合」自动拼对（留出准确率≈各单因子之积≈1.0）。",GREEN,15),
        ("→ 结论：A 类组合泛化在此数据集上不是瓶颈；要测它需换「因子会交互/多物体绑定」任务。详见 docs/12、docs/13。",ACCENT,15),
    ]))
    rows.append(tblock(title="4 个留出组合的实际生成（每格=同一 prompt 的 10 个种子；均为「一张不进训练」的组合）", sub="全部正确：mint-cube / blue-cylinder / yellow-sphere / purple-capsule"))
    imgs=[]
    for fn in ("heldout_4_0.png","heldout_6_1.png","heldout_2_2.png","heldout_7_3.png"):
        p=os.path.join(HELD,"eval_full",fn)
        if os.path.exists(p): imgs.append(load(p,1260))
    for im in imgs: rows.append(im)
    stack(rows, r"D:\Pi\runs\report_heldout.png")

if __name__=="__main__":
    main()
