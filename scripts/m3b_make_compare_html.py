"""直观对比页：每条 caption 一行 = 训练集原图(VAE重建) | π 生成(4 seed) | DiT-D1 生成(4 seed)，
π 与 DiT 各带一个"生成问题记录"文本框（localStorage 自动保存，可导出 JSON / Markdown）。

用法: python scripts/m3b_make_compare_html.py
"""
import base64, json, os

CAPS16 = r"D:\Pi\runs\m2\qb\caps16.json"
CAPSFULL = r"D:\Pi\runs\real\qwen15k\caps_full.json"
ORIG = r"D:\Pi\runs\m3b\cloud\compare\orig"
PI = r"D:\Pi\runs\m3\cloud\samples\pi_v2a"
DIT = r"D:\Pi\runs\m3b\cloud\samples\dit_D1"
OUT = r"D:\Pi\runs\m3b\cloud\compare\compare_pi_vs_dit.html"


def b64(p):
    return "data:image/png;base64," + base64.b64encode(open(p, "rb").read()).decode()


def load_meta(d):
    m = json.load(open(os.path.join(d, "meta.json"), encoding="utf-8"))
    by = {}
    for r in m:
        by[(int(r["cap_idx"]), int(r["seed"]))] = r["file"]
    return by


def main():
    caps = json.load(open(CAPS16, encoding="utf-8"))
    full = json.load(open(CAPSFULL, encoding="utf-8"))
    pi_meta = load_meta(PI)
    dit_meta = load_meta(DIT)

    rows = []
    for ci in range(16):
        gi = caps["indices"][ci]
        cap = caps["captions"][ci]
        zh = (full[gi].get("caption_zh") if isinstance(full, list) else full.get(str(gi), {}).get("caption_zh")) or ""
        orig = b64(os.path.join(ORIG, f"cap{ci}.png"))
        pi_imgs = [f'<img src="{b64(os.path.join(PI, pi_meta[(ci,s)]))}">' for s in range(4)]
        dit_imgs = [f'<img src="{b64(os.path.join(DIT, dit_meta[(ci,s)]))}">' for s in range(4)]
        rows.append({
            "ci": ci, "cap": cap, "zh": zh, "orig": orig,
            "pi": "".join(pi_imgs), "dit": "".join(dit_imgs),
        })
    data_json = json.dumps(rows, ensure_ascii=False)

    TPL = r"""<!doctype html><html lang="zh"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>π vs DiT vs 原图 · 对比与问题记录</title>
<style>
 body{font-family:-apple-system,Segoe UI,"Microsoft YaHei",sans-serif;margin:0;background:#f5f6f8;color:#222}
 .wrap{max-width:1320px;margin:0 auto;padding:16px}
 h1{font-size:19px;margin:6px 0}
 .top{background:#fff;border:1px solid #e3e6ea;border-radius:12px;padding:14px;line-height:1.6;margin-bottom:12px}
 .muted{color:#667;font-size:13px}
 .toolbar{position:sticky;top:0;background:#fff;border:1px solid #e3e6ea;border-radius:10px;padding:10px;margin-bottom:12px;z-index:5;display:flex;gap:10px;align-items:center}
 .btn{border:0;border-radius:9px;padding:8px 14px;font-size:14px;cursor:pointer;background:#2563eb;color:#fff}
 .btn.gray{background:#e5e7eb;color:#111}
 .card{background:#fff;border:1px solid #e3e6ea;border-radius:14px;padding:14px;margin-bottom:14px}
 .cap{font-size:15px;line-height:1.5;background:#f0f6ff;border-left:4px solid #2563eb;padding:8px 12px;border-radius:8px;margin-bottom:12px}
 .cap b{color:#1d4ed8}
 .zh{color:#0f172a;margin-top:3px}
 .cols{display:flex;gap:16px;flex-wrap:wrap}
 .grp{flex:1 1 300px;min-width:280px}
 .lab{font-weight:600;font-size:13px;margin-bottom:6px;color:#334155}
 .lab.orig{color:#059669}.lab.pi{color:#7c3aed}.lab.dit{color:#db2777}
 .imgs{display:grid;grid-template-columns:1fr 1fr;gap:6px}
 .imgs.single{grid-template-columns:1fr}
 .imgs img{width:100%;border-radius:8px;border:1px solid #ddd;display:block;background:#000}
 textarea{width:100%;box-sizing:border-box;min-height:66px;margin-top:8px;border:1px solid #cbd5e1;border-radius:8px;padding:8px;font-size:13px;font-family:inherit;resize:vertical}
 .saved{font-size:12px;color:#059669}
</style></head><body><div class="wrap">
 <h1>π vs DiT(D1) vs 训练集原图 · 直观对比 + 问题记录</h1>
 <div class="top">
  <div>每条 caption：左侧<b>训练集原图</b>（qwen15k 对应索引的 VAE 重建，≈原图）；中间 <b>π_v2a(L)</b> 生成 4 个 seed；右侧 <b>DiT(D1,w512·d24)</b> 生成 4 个 seed。</div>
  <div class="muted">在 π / DiT 下方的框里写各自的生成问题（如构图/主体/纹理/多物体/文字等），内容自动存在本机浏览器；写完点"导出问题 JSON/Markdown"回传给我，用于后续优化。</div>
 </div>
 <div class="toolbar">
  <button class="btn" id="exj">导出问题 JSON</button>
  <button class="btn gray" id="exm">导出问题 Markdown</button>
  <button class="btn gray" id="exc">复制全文</button>
  <span class="saved" id="sv"></span>
 </div>
 <div id="rows"></div>
</div>
<script>
const DATA = __DATA__;
const KEY="m3b_compare_notes_v1";
let notes = {};
try{ notes = JSON.parse(localStorage.getItem(KEY)||"{}"); }catch(e){ notes={}; }
function esc(s){return String(s==null?"":s).replace(/[&<>]/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;"}[c]));}
function save(){ localStorage.setItem(KEY, JSON.stringify(notes)); document.getElementById("sv").textContent="已自动保存 "+new Date().toLocaleTimeString(); }
function render(){
  const host=document.getElementById("rows"); let h="";
  DATA.forEach(it=>{
    const pi=(notes[it.ci]&&notes[it.ci].pi)||"";
    const dit=(notes[it.ci]&&notes[it.ci].dit)||"";
    h+=`<div class="card">
      <div class="cap"><b>#${it.ci} ${esc(it.cap)}</b><div class="zh">${esc(it.zh)}</div></div>
      <div class="cols">
        <div class="grp"><div class="lab orig">训练集原图</div><div class="imgs single"><img src="${it.orig}"></div></div>
        <div class="grp"><div class="lab pi">π_v2a(L) 生成 · 4 seed</div><div class="imgs">${it.pi}</div>
          <textarea data-ci="${it.ci}" data-arm="pi" placeholder="π 生成的问题…">${esc(pi)}</textarea></div>
        <div class="grp"><div class="lab dit">DiT(D1) 生成 · 4 seed</div><div class="imgs">${it.dit}</div>
          <textarea data-ci="${it.ci}" data-arm="dit" placeholder="DiT 生成的问题…">${esc(dit)}</textarea></div>
      </div>
    </div>`;
  });
  host.innerHTML=h;
  host.querySelectorAll("textarea").forEach(t=>{
    t.addEventListener("input",()=>{ const ci=t.dataset.ci,arm=t.dataset.arm; notes[ci]=notes[ci]||{}; notes[ci][arm]=t.value; save(); });
  });
}
function dl(name,text,type){const b=new Blob([text],{type:type||"application/json"});const a=document.createElement("a");a.href=URL.createObjectURL(b);a.download=name;a.click();}
document.getElementById("exj").onclick=()=>{const o={};DATA.forEach(it=>{o[it.ci]={caption:it.cap,pi:(notes[it.ci]||{}).pi||"",dit:(notes[it.ci]||{}).dit||""};});dl("m3b_compare_notes.json",JSON.stringify(o,null,2));};
document.getElementById("exm").onclick=()=>{let s="# π vs DiT 生成问题记录\n\n";DATA.forEach(it=>{const n=notes[it.ci]||{};if((n.pi||"").trim()||(n.dit||"").trim()){s+=`## #${it.ci} ${it.cap}\n`;if((n.pi||"").trim())s+=`- π：${n.pi}\n`;if((n.dit||"").trim())s+=`- DiT：${n.dit}\n`;s+="\n";}});dl("m3b_compare_notes.md",s,"text/markdown");};
document.getElementById("exc").onclick=()=>{const o={};DATA.forEach(it=>{o[it.ci]={caption:it.cap,pi:(notes[it.ci]||{}).pi||"",dit:(notes[it.ci]||{}).dit||""};});navigator.clipboard.writeText(JSON.stringify(o,null,2));};
render();
</script></body></html>"""

    html = TPL.replace("__DATA__", data_json)
    open(OUT, "w", encoding="utf-8").write(html)
    print("wrote", OUT, "size_MB", round(os.path.getsize(OUT) / 1e6, 2), "rows", len(rows))


if __name__ == "__main__":
    main()
