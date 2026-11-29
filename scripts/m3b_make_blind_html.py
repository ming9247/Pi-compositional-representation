"""M3b 盲评「判断题式」自包含 HTML（DiT 单表；与 M3 页面同格式，保证评审标准一致）。

与 m3_make_blind_html.py 的唯一区别：样本目录/输出/标题/localStorage key 可参数化。
用法:
  python scripts/m3b_make_blind_html.py --samples runs/m3b/cloud/samples/dit_D1 \
      --out runs/m3b/cloud/blind/dit_D1/blind_review.html --key m3b_blind_ditD1
"""
import argparse
import base64
import json
import os

CAPS16 = r"D:\Pi\runs\m2\qb\caps16.json"
CAPSFULL = r"D:\Pi\runs\real\qwen15k\caps_full.json"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--key", default="m3b_blind_v1")
    ap.add_argument("--title", default="生成质量盲评 · 判断题")
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    meta = json.load(open(os.path.join(args.samples, "meta.json"), encoding="utf-8"))
    caps16 = json.load(open(CAPS16, encoding="utf-8"))
    capsfull = json.load(open(CAPSFULL, encoding="utf-8"))
    zh = {}
    for i, gi in enumerate(caps16["indices"]):
        zh[i] = (capsfull[gi].get("caption_zh") or "")

    items = []
    for m in meta:
        p = os.path.join(args.samples, m["file"])
        b64 = base64.b64encode(open(p, "rb").read()).decode()
        items.append({
            "cap_idx": int(m["cap_idx"]),
            "seed": int(m["seed"]),
            "caption": m["caption"],
            "caption_zh": zh.get(int(m["cap_idx"]), ""),
            "src": "data:image/png;base64," + b64,
        })
    data_json = json.dumps(items, ensure_ascii=False)

    TEMPLATE = r"""<!doctype html>
<html lang="zh"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>__TITLE__</title>
<style>
 body{font-family:-apple-system,Segoe UI,Roboto,Helvetica,Arial,"Microsoft YaHei",sans-serif;margin:0;background:#f5f6f8;color:#222}
 .wrap{max-width:860px;margin:0 auto;padding:18px}
 h1{font-size:20px;margin:8px 0}
 .intro{background:#fff;border:1px solid #e3e6ea;border-radius:12px;padding:16px;line-height:1.7}
 .muted{color:#667}
 .btn{display:inline-block;border:0;border-radius:10px;padding:10px 18px;font-size:15px;cursor:pointer;background:#2563eb;color:#fff}
 .btn.gray{background:#e5e7eb;color:#111}
 .btn:disabled{opacity:.5;cursor:default}
 .card{background:#fff;border:1px solid #e3e6ea;border-radius:14px;padding:16px;margin-top:14px}
 .cap{font-size:16px;line-height:1.6;background:#f0f6ff;border-left:4px solid #2563eb;padding:10px 12px;border-radius:8px}
 .cap b{color:#1d4ed8}
 .capzh{font-size:16px;line-height:1.6;color:#0f172a;margin-top:4px}
 .imgbox{text-align:center;margin:14px 0}
 .imgbox img{width:100%;max-width:420px;image-rendering:auto;border-radius:10px;border:1px solid #ddd}
 .row{display:flex;gap:12px;justify-content:center;margin-top:8px}
 .yes{background:#16a34a}.no{background:#dc2626}
 .bar{height:10px;background:#e5e7eb;border-radius:6px;overflow:hidden;margin-top:10px}
 .bar>i{display:block;height:100%;background:#2563eb;width:0}
 .kbd{font-family:monospace;background:#eef;border:1px solid #ccd;border-radius:4px;padding:0 5px}
 .hidden{display:none}
 .sum{white-space:pre-wrap;font-family:ui-monospace,Consolas,monospace;font-size:13px;background:#0f172a;color:#e2e8f0;padding:12px;border-radius:10px;overflow:auto}
 .big{font-size:22px;font-weight:700}
 .ok{color:#16a34a}.bad{color:#dc2626}
 table{border-collapse:collapse;width:100%;font-size:13px} td,th{border:1px solid #e3e6ea;padding:5px 7px} th{background:#f3f4f6}
</style></head><body><div class="wrap">

<div id="intro" class="intro">
  <h1>__TITLE__</h1>
  <p>你将逐张看到 <b>64 张图</b>（顺序已打乱、不显示来源）。每张图配一句 caption。
  请只判断：<b>图中是否能辨认出这句 caption 描述的<b>主体 / 场景</b></b>。<br>
  <span class="muted">注意：只判"能不能认出主体/场景"，<b>不评价画质是否干净/好看</b>；认不出就点"否"。</span></p>
  <p>快捷键：<span class="kbd">1</span>=是，<span class="kbd">2</span>=否，<span class="kbd">←</span> 上一题。进度自动保存在本机浏览器。</p>
  <p>评审人：<input id="rname" placeholder="输入你的名字/代号" style="padding:8px;border:1px solid #ccc;border-radius:8px;width:220px"></p>
  <button class="btn" id="start">开始（共 64 题）</button>
  <button class="btn gray" id="resume" style="display:none">继续上次（<span id="rprog"></span>）</button>
</div>

<div id="quiz" class="hidden">
  <div style="display:flex;justify-content:space-between;align-items:center">
    <div>第 <b id="qno">1</b> / <span id="qtotal">64</span> 题</div>
    <div class="muted" id="revtag"></div>
  </div>
  <div class="bar"><i id="prog"></i></div>
  <div class="card">
    <div class="cap">caption：<b id="cap"></b><div class="capzh" id="capzh"></div></div>
    <div class="imgbox"><img id="img" alt="generated"></div>
    <div class="row">
      <button class="btn yes" id="yes">是（可辨认）</button>
      <button class="btn no" id="no">否</button>
      <button class="btn gray" id="back">上一题</button>
    </div>
  </div>
</div>

<div id="result" class="hidden">
  <h1>评分结果</h1>
  <div class="card">
    <div class="big" id="headline"></div>
    <div id="details" style="margin-top:10px"></div>
    <div style="margin-top:12px">
      <button class="btn" id="export">导出结果 JSON</button>
      <button class="btn gray" id="exportcsv">导出 CSV</button>
      <button class="btn gray" id="copy">复制结果文本</button>
      <button class="btn gray" id="restart">重做</button>
    </div>
    <p class="muted" style="margin-top:10px">把导出的 JSON/文本回传给我即可统计（含 Wilson 95% CI）。</p>
    <div class="sum" id="rawsum" style="margin-top:8px"></div>
  </div>
</div>

<script>
const DATA = __DATA__;
const KEY = "__KEY__";
let order = [], ans = [], idx = 0, reviewer = "";
function mulberry(seed){return function(){seed|=0;seed=seed+0x6D2B79F5|0;let t=Math.imul(seed^seed>>>15,1|seed);t=t+Math.imul(t^t>>>7,61|t)^t;return((t^t>>>14)>>>0)/4294967296;}}
function shuffle(a){const r=mulberry(20261125);for(let i=a.length-1;i>0;i--){const j=Math.floor(r()*(i+1));[a[i],a[j]]=[a[j],a[i]];}return a;}
function $(id){return document.getElementById(id);}
function save(){localStorage.setItem(KEY,JSON.stringify({reviewer,order,ans,idx}));}
function load(){try{return JSON.parse(localStorage.getItem(KEY));}catch(e){return null;}}
function wilson(k,n,z=1.96){if(!n)return[0,0];const p=k/n,den=1+z*z/n,center=(p+z*z/(2*n))/den,marg=z*Math.sqrt(p*(1-p)/n+z*z/(4*n*n))/den;return [Math.max(0,center-marg),Math.min(1,center+marg)];}

function startQuiz(resume){
  let st = resume ? load() : null;
  if(st && st.order && st.order.length===DATA.length){ order=st.order; ans=st.ans||[]; idx=st.idx||0; reviewer=st.reviewer||$("rname").value||"reviewer"; }
  else { order = shuffle(DATA.map((_,i)=>i)); ans = new Array(DATA.length).fill(null); idx=0; reviewer=$("rname").value.trim()||"reviewer"; }
  $("revtag").textContent="评审："+reviewer;
  $("intro").classList.add("hidden"); $("quiz").classList.remove("hidden");
  render();
}
function render(){
  if(idx>=order.length){return finish();}
  const it = DATA[order[idx]];
  $("qno").textContent=idx+1; $("qtotal").textContent=order.length;
  $("cap").textContent=it.caption;
  $("capzh").textContent=it.caption_zh||"";
  $("img").src=it.src;
  $("prog").style.width=(100*idx/order.length)+"%";
  save();
}
function answer(v){
  if(idx>=order.length)return;
  ans[idx]=v; idx++; if(idx>=order.length){finish();} else {render();}
}
function back(){ if(idx>0){idx--; render();} }
function finish(){
  save();
  let yes=0,tot=order.length; const byCap={};
  order.forEach((oi,qi)=>{const it=DATA[oi]; const a=ans[qi]; byCap[it.cap_idx]=byCap[it.cap_idx]||{n:0,y:0}; byCap[it.cap_idx].n++; if(a===true){yes++;byCap[it.cap_idx].y++;}});
  const caps=Object.keys(byCap); let capYes=0; caps.forEach(c=>{if(byCap[c].y>=1)capYes++;});
  const imgRate=yes/tot, capRate=capYes/caps.length;
  const wi=wilson(yes,tot), wc=wilson(capYes,caps.length);
  $("headline").innerHTML="每题(per-caption)可辨认率 <span class='ok'>"+(100*capRate).toFixed(1)+"%</span>（"+capYes+"/"+caps.length+"），Wilson95%CI ["+(100*wc[0]).toFixed(1)+"%, "+(100*wc[1]).toFixed(1)+"%]";
  let rows="<table><tr><th>caption#</th><th>可辨认张数/4</th><th>该题(任一可辨)</th></tr>";
  caps.sort((a,b)=>a-b).forEach(c=>{rows+="<tr><td>"+c+"</td><td>"+byCap[c].y+"/"+byCap[c].n+"</td><td>"+(byCap[c].y>=1?"是":"否")+"</td></tr>";});
  rows+="</table>";
  $("details").innerHTML="<div>逐图可辨认率 "+(100*imgRate).toFixed(1)+"%（"+yes+"/"+tot+"），Wilson95%CI ["+(100*wi[0]).toFixed(1)+"%, "+(100*wi[1]).toFixed(1)+"%]</div>"+rows;
  const summary={reviewer,per_caption_rate:capRate,per_caption_yes:capYes,per_caption_n:caps.length,per_caption_wilson:wc,per_image_rate:imgRate,per_image_yes:yes,per_image_n:tot,per_image_wilson:wi,answers:order.map((oi,qi)=>({cap_idx:DATA[oi].cap_idx,seed:DATA[oi].seed,caption:DATA[oi].caption,yes:ans[qi]}))};
  $("rawsum").textContent=JSON.stringify({reviewer,per_caption_rate:capRate,per_image_rate:imgRate,per_caption_yes:capYes,tot:yes},null,1);
  window.__RESULT__=summary;
  $("quiz").classList.add("hidden"); $("result").classList.remove("hidden");
}
function dl(name,text,type){const b=new Blob([text],{type:type||"application/json"});const a=document.createElement("a");a.href=URL.createObjectURL(b);a.download=name;a.click();}
$("start").onclick=()=>startQuiz(false);
$("yes").onclick=()=>answer(true); $("no").onclick=()=>answer(false); $("back").onclick=back;
$("export").onclick=()=>dl("m3b_blind_"+reviewer+".json",JSON.stringify(window.__RESULT__,null,2));
$("exportcsv").onclick=()=>{let s="cap_idx,seed,caption,yes\n";window.__RESULT__.answers.forEach(a=>{s+=a.cap_idx+","+a.seed+",\""+String(a.caption).replace(/"/g,'""')+"\","+(a.yes?"1":"0")+"\n";});dl("m3b_blind_"+reviewer+".csv",s,"text/csv");};
$("copy").onclick=()=>{navigator.clipboard.writeText(JSON.stringify(window.__RESULT__));};
$("restart").onclick=()=>{localStorage.removeItem(KEY);location.reload();};
(function(){const st=load(); if(st&&st.ans&&st.order&&st.order.length===DATA.length){const done=st.ans.filter(x=>x!==null).length; $("resume").style.display="inline-block"; $("rprog").textContent=done+"/"+st.order.length; $("resume").onclick=()=>startQuiz(true);}})();
document.addEventListener("keydown",e=>{ if($("quiz").classList.contains("hidden"))return; if(e.key==="1")answer(true); else if(e.key==="2")answer(false); else if(e.key==="ArrowLeft")back(); });
</script></div></body></html>"""

    html = TEMPLATE.replace("__DATA__", data_json).replace("__KEY__", args.key).replace("__TITLE__", args.title)
    open(args.out, "w", encoding="utf-8").write(html)
    print("wrote", args.out, "size_MB", round(os.path.getsize(args.out) / 1e6, 2), "items", len(items))


if __name__ == "__main__":
    main()
