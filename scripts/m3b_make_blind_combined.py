"""M3b 合并盲评页：把多个臂（如 dit_D1、dit_D2）的样本合成一张自包含判断题页，
两臂图片整体随机混排、隐藏臂别，一次打完。导出 JSON 的每条答案含 arm，便于事后按臂统计。

用法:
  python scripts/m3b_make_blind_combined.py \
    --arm dit_D1=runs/m3b/cloud/samples/dit_D1 \
    --arm dit_D2=runs/m3b/cloud/samples/dit_D2 \
    --out runs/m3b/cloud/blind/combined/blind_review.html \
    --key m3b_blind_combined --title "生成质量盲评（判断题）"
"""
import argparse, base64, json, os

CAPS16 = r"D:\Pi\runs\m2\qb\caps16.json"
CAPSFULL = r"D:\Pi\runs\real\qwen15k\caps_full.json"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", action="append", required=True, help="name=dir，可多次")
    ap.add_argument("--out", required=True)
    ap.add_argument("--key", default="m3b_blind_combined")
    ap.add_argument("--title", default="生成质量盲评（判断题）")
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    caps16 = json.load(open(CAPS16, encoding="utf-8"))
    capsfull = json.load(open(CAPSFULL, encoding="utf-8"))
    zh = {i: (capsfull[gi].get("caption_zh") or "") for i, gi in enumerate(caps16["indices"])}

    items = []
    arms = []
    for spec in args.arm:
        name, d = spec.split("=", 1)
        arms.append(name)
        meta = json.load(open(os.path.join(d, "meta.json"), encoding="utf-8"))
        for m in meta:
            p = os.path.join(d, m["file"])
            b64 = base64.b64encode(open(p, "rb").read()).decode()
            items.append({
                "arm": name,
                "cap_idx": int(m["cap_idx"]),
                "seed": int(m["seed"]),
                "caption": m["caption"],
                "caption_zh": zh.get(int(m["cap_idx"]), ""),
                "src": "data:image/png;base64," + b64,
            })
    data_json = json.dumps(items, ensure_ascii=False)
    arms_json = json.dumps(arms, ensure_ascii=False)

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
 .card{background:#fff;border:1px solid #e3e6ea;border-radius:14px;padding:16px;margin-top:14px}
 .cap{font-size:16px;line-height:1.6;background:#f0f6ff;border-left:4px solid #2563eb;padding:10px 12px;border-radius:8px}
 .cap b{color:#1d4ed8}
 .capzh{font-size:16px;line-height:1.6;color:#0f172a;margin-top:4px}
 .imgbox{text-align:center;margin:14px 0}
 .imgbox img{width:100%;max-width:420px;border-radius:10px;border:1px solid #ddd}
 .row{display:flex;gap:12px;justify-content:center;margin-top:8px}
 .yes{background:#16a34a}.no{background:#dc2626}
 .bar{height:10px;background:#e5e7eb;border-radius:6px;overflow:hidden;margin-top:10px}
 .bar>i{display:block;height:100%;background:#2563eb;width:0}
 .kbd{font-family:monospace;background:#eef;border:1px solid #ccd;border-radius:4px;padding:0 5px}
 .hidden{display:none}
 .sum{white-space:pre-wrap;font-family:ui-monospace,Consolas,monospace;font-size:13px;background:#0f172a;color:#e2e8f0;padding:12px;border-radius:10px;overflow:auto}
 .big{font-size:18px;font-weight:700}
 table{border-collapse:collapse;width:100%;font-size:13px} td,th{border:1px solid #e3e6ea;padding:5px 7px} th{background:#f3f4f6}
</style></head><body><div class="wrap">

<div id="intro" class="intro">
  <h1>__TITLE__</h1>
  <p>你将逐张看到 <b id="ntot">128</b> 张图（两组模型混在一起、顺序已打乱、不显示来源）。每张图配一句 caption。
  请只判断：<b>图中是否能辨认出这句 caption 描述的<b>主体 / 场景</b></b>。<br>
  <span class="muted">只判"能不能认出主体/场景"，<b>不评价画质是否干净/好看</b>；认不出就点"否"。</span></p>
  <p>快捷键：<span class="kbd">1</span>=是，<span class="kbd">2</span>=否，<span class="kbd">←</span> 上一题。进度自动保存。</p>
  <p>评审人：<input id="rname" placeholder="输入你的名字/代号" style="padding:8px;border:1px solid #ccc;border-radius:8px;width:220px"></p>
  <button class="btn" id="start">开始（共 <span id="ntot2">128</span> 题）</button>
  <button class="btn gray" id="resume" style="display:none">继续上次（<span id="rprog"></span>）</button>
</div>

<div id="quiz" class="hidden">
  <div style="display:flex;justify-content:space-between;align-items:center">
    <div>第 <b id="qno">1</b> / <span id="qtotal">128</span> 题</div>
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
    <div id="details" style="margin-top:10px"></div>
    <div style="margin-top:12px">
      <button class="btn" id="export">导出结果 JSON（回传给我）</button>
      <button class="btn gray" id="exportcsv">导出 CSV</button>
      <button class="btn gray" id="copy">复制结果文本</button>
      <button class="btn gray" id="restart">重做</button>
    </div>
    <p class="muted" style="margin-top:10px">把导出的 JSON 回传即可统计（含 per-arm 可辨认率 + Wilson 95% CI）。</p>
    <div class="sum" id="rawsum" style="margin-top:8px"></div>
  </div>
</div>

<script>
const DATA = __DATA__;
const ARMS = __ARMS__;
const KEY = "__KEY__";
let order = [], ans = [], idx = 0, reviewer = "";
document.getElementById("ntot").textContent=DATA.length;
document.getElementById("ntot2").textContent=DATA.length;
document.getElementById("qtotal").textContent=DATA.length;
function mulberry(seed){return function(){seed|=0;seed=seed+0x6D2B79F5|0;let t=Math.imul(seed^seed>>>15,1|seed);t=t+Math.imul(t^t>>>7,61|t)^t;return((t^t>>>14)>>>0)/4294967296;}}
function shuffle(a){const r=mulberry(20261126);for(let i=a.length-1;i>0;i--){const j=Math.floor(r()*(i+1));[a[i],a[j]]=[a[j],a[i]];}return a;}
function $(id){return document.getElementById(id);}
function save(){localStorage.setItem(KEY,JSON.stringify({reviewer,order,ans,idx}));}
function load(){try{return JSON.parse(localStorage.getItem(KEY));}catch(e){return null;}}
function wilson(k,n,z=1.96){if(!n)return[0,0];const p=k/n,den=1+z*z/n,center=(p+z*z/(2*n))/den,marg=z*Math.sqrt(p*(1-p)/n+z*z/(4*n*n))/den;return [Math.max(0,center-marg),Math.min(1,center+marg)];}
function startQuiz(resume){let st=resume?load():null;
  if(st&&st.order&&st.order.length===DATA.length){order=st.order;ans=st.ans||[];idx=st.idx||0;reviewer=st.reviewer||$("rname").value||"reviewer";}
  else{order=shuffle(DATA.map((_,i)=>i));ans=new Array(DATA.length).fill(null);idx=0;reviewer=$("rname").value.trim()||"reviewer";}
  $("revtag").textContent="评审："+reviewer;$("intro").classList.add("hidden");$("quiz").classList.remove("hidden");render();}
function render(){if(idx>=order.length){return finish();}const it=DATA[order[idx]];
  $("qno").textContent=idx+1;$("cap").textContent=it.caption;$("capzh").textContent=it.caption_zh||"";
  $("img").src=it.src;$("prog").style.width=(100*idx/order.length)+"%";save();}
function answer(v){if(idx>=order.length)return;ans[idx]=v;idx++;if(idx>=order.length){finish();}else{render();}}
function back(){if(idx>0){idx--;render();}}
function finish(){save();
  const byCap={}; const armYes={}; const armTot={};
  ARMS.forEach(a=>{armYes[a]=0;armTot[a]=0;});
  order.forEach((oi,qi)=>{const it=DATA[oi];const a=ans[qi];const key=it.arm+"#"+it.cap_idx;
    byCap[key]=byCap[key]||{arm:it.arm,cap:it.cap_idx,n:0,y:0};byCap[key].n++;
    armTot[it.arm]++; if(a===true){byCap[key].y++;armYes[it.arm]++;}});
  const res={}; ARMS.forEach(a=>{const caps=Object.keys(byCap).filter(k=>byCap[k].arm===a);
    let cy=0;caps.forEach(k=>{if(byCap[k].y>=1)cy++;});
    const capRate=caps.length?cy/caps.length:0, imgRate=armTot[a]?armYes[a]/armTot[a]:0;
    res[a]={per_caption_yes:cy,per_caption_n:caps.length,per_caption_rate:capRate,per_caption_wilson:wilson(cy,caps.length),
            per_image_yes:armYes[a],per_image_n:armTot[a],per_image_rate:imgRate,per_image_wilson:wilson(armYes[a],armTot[a])};});
  let html="";
  ARMS.forEach(a=>{const r=res[a];
    html+="<div class='big'>"+a+"：每题可辨率 "+(100*r.per_caption_rate).toFixed(1)+"%（"+r.per_caption_yes+"/"+r.per_caption_n+"），Wilson95%CI ["+(100*r.per_caption_wilson[0]).toFixed(1)+"%, "+(100*r.per_caption_wilson[1]).toFixed(1)+"%]；逐图 "+(100*r.per_image_rate).toFixed(1)+"%</div>";});
  $("details").innerHTML=html;
  const summary={reviewer,arms:res,
    answers:order.map((oi,qi)=>({arm:DATA[oi].arm,cap_idx:DATA[oi].cap_idx,seed:DATA[oi].seed,caption:DATA[oi].caption,yes:ans[qi]}))};
  $("rawsum").textContent=JSON.stringify({reviewer,arms:res},null,1);
  window.__RESULT__=summary;
  $("quiz").classList.add("hidden");$("result").classList.remove("hidden");}
function dl(name,text,type){const b=new Blob([text],{type:type||"application/json"});const a=document.createElement("a");a.href=URL.createObjectURL(b);a.download=name;a.click();}
$("start").onclick=()=>startQuiz(false);$("yes").onclick=()=>answer(true);$("no").onclick=()=>answer(false);$("back").onclick=back;
$("export").onclick=()=>dl("m3b_blind_combined_"+reviewer+".json",JSON.stringify(window.__RESULT__,null,2));
$("exportcsv").onclick=()=>{let s="arm,cap_idx,seed,caption,yes\n";window.__RESULT__.answers.forEach(a=>{s+=a.arm+","+a.cap_idx+","+a.seed+",\""+String(a.caption).replace(/"/g,'""')+"\","+(a.yes?"1":"0")+"\n";});dl("m3b_blind_combined_"+reviewer+".csv",s,"text/csv");};
$("copy").onclick=()=>{navigator.clipboard.writeText(JSON.stringify(window.__RESULT__));};
$("restart").onclick=()=>{localStorage.removeItem(KEY);location.reload();};
(function(){const st=load();if(st&&st.ans&&st.order&&st.order.length===DATA.length){const done=st.ans.filter(x=>x!==null).length;$("resume").style.display="inline-block";$("rprog").textContent=done+"/"+st.order.length;$("resume").onclick=()=>startQuiz(true);}})();
document.addEventListener("keydown",e=>{if($("quiz").classList.contains("hidden"))return;if(e.key==="1")answer(true);else if(e.key==="2")answer(false);else if(e.key==="ArrowLeft")back();});
</script></div></body></html>"""

    html = (TEMPLATE.replace("__DATA__", data_json)
                    .replace("__ARMS__", arms_json)
                    .replace("__KEY__", args.key)
                    .replace("__TITLE__", args.title))
    open(args.out, "w", encoding="utf-8").write(html)
    print("wrote", args.out, "size_MB", round(os.path.getsize(args.out) / 1e6, 2),
          "items", len(items), "arms", arms)


if __name__ == "__main__":
    main()
