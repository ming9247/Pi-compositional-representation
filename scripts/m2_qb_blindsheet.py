"""M2-Q-B 盲评表：把 sample_v3 某臂产物拼成「行=caption，列=seed」的带标签图 + HTML。

供人眼盲评（可辨认物体/场景 0/1）。说明：本机自动不可替代人工盲评，AI 预筛另行记录。
用法: python scripts/m2_qb_blindsheet.py --dir runs/m2/qb/samples/pi_v2a --out runs/m2/qb/blind
"""
import argparse
import json
import os

from PIL import Image, ImageDraw, ImageFont


def load_font(sz):
    for p in [r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\simhei.ttf",
              r"C:\Windows\Fonts\arial.ttf"]:
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, sz)
            except Exception:
                pass
    return ImageFont.load_default()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cols-per-row", type=int, default=4)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    meta = json.load(open(os.path.join(args.dir, "meta.json"), encoding="utf-8"))
    # 结构: cap_idx -> [ (seed, file), ... ]
    groups = {}
    for m in meta:
        groups.setdefault(int(m["cap_idx"]), []).append((int(m["seed"]), m["file"]))
    caps = sorted(groups)

    font = load_font(16)
    lab_h, pad = 42, 6
    im0 = Image.open(os.path.join(args.dir, groups[caps[0]][0][1]))
    W, H = im0.size
    n_seed = max(len(groups[c]) for c in caps)
    grid_w = n_seed * W + pad * (n_seed - 1)
    row_h = H + lab_h
    canvas = Image.new("RGB", (grid_w + 2 * pad, len(caps) * (row_h + pad) + pad), (255, 255, 255))
    d = ImageDraw.Draw(canvas)
    recs = []
    for r, c in enumerate(caps):
        y = pad + r * (row_h + pad)
        cap_txt = groups_title = ""
        # caption 从 meta 里取（同 cap 的任一记录）
        for m in meta:
            if int(m["cap_idx"]) == c:
                cap_txt = m["caption"]
                break
        d.text((pad + 2, y + 2), f"#{c} {cap_txt[:110]}", fill=(0, 0, 0), font=font)
        for k, (seed, fn) in enumerate(sorted(groups[c])):
            im = Image.open(os.path.join(args.dir, fn)).convert("RGB")
            canvas.paste(im, (pad + k * (W + pad), y + lab_h))
            d.text((pad + k * (W + pad) + 2, y + lab_h - 16), f"seed{seed}", fill=(120, 120, 120), font=font)
            recs.append({"cap_idx": c, "seed": seed, "file": fn, "caption": cap_txt})
    png = os.path.join(args.out, "blind_sheet.png")
    canvas.save(png)

    # HTML（可点击大图 + 打分占位）
    rows = []
    for c in caps:
        cap_txt = next((m["caption"] for m in meta if int(m["cap_idx"]) == c), "")
        imgs = "".join(
            f'<figure><img src="{os.path.relpath(os.path.join(args.dir, fn), args.out).replace(chr(92), "/")}" width="200">'
            f'<figcaption>seed {seed}</figcaption></figure>'
            for seed, fn in sorted(groups[c]))
        rows.append(f'<tr><td style="max-width:280px">{c}. {cap_txt}</td><td>{imgs}</td>'
                    f'<td><input type="text" size="3" placeholder="0/1"></td></tr>')
    html = ("<html><head><meta charset='utf-8'><style>td{border:1px solid #ccc;padding:6px;"
            "vertical-align:top}figure{display:inline-block;margin:4px}</style></head><body>"
            "<h3>M2-Q-B 盲评表（判：图中是否能辨认出 caption 描述的物体/场景，0/1）</h3>"
            "<table><tr><th>caption</th><th>生成图（4 seeds）</th><th>可辨认(0/1)</th></tr>"
            + "".join(rows) + "</table></body></html>")
    hp = os.path.join(args.out, "blind_sheet.html")
    open(hp, "w", encoding="utf-8").write(html)
    json.dump(recs, open(os.path.join(args.out, "blind_meta.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print("saved", png, canvas.size)
    print("saved", hp)


if __name__ == "__main__":
    main()
