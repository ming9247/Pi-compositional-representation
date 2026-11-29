# -*- coding: utf-8 -*-
"""Build results-only release archive: docs + metric JSON/MD + figures + SHA256 manifest.
Also writes RETAINED_DATA_MANIFEST.tsv and RELEASE_NOTES.md."""
import os, io, sys, shutil, hashlib, time

ROOT = r"D:\Pi"
REL = os.path.join(ROOT, "_release")
STAGE = os.path.join(REL, "Pi_v0.47_release")
ZIP = os.path.join(REL, "Pi_v0.47_release.zip")

def sha256(p, chunk=1<<20):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b: break
            h.update(b)
    return h.hexdigest()

def human(n):
    for u in ["B","KB","MB","GB"]:
        if n < 1024: return "%.1f %s" % (n, u)
        n/=1024.0
    return "%.1f TB" % n

def tree_size(p):
    t=0;c=0
    for dp,dn,fn in os.walk(p):
        for f in fn:
            try: t+=os.path.getsize(os.path.join(dp,f)); c+=1
            except OSError: pass
    return t,c

def main():
    if os.path.exists(STAGE): shutil.rmtree(STAGE)
    os.makedirs(STAGE)

    # 1) docs
    shutil.copytree(os.path.join(ROOT,"docs"), os.path.join(STAGE,"docs"))
    # 2) root README + requirements
    for f in ["README.md","requirements-cloud.txt"]:
        src=os.path.join(ROOT,f)
        if os.path.exists(src): shutil.copy2(src, os.path.join(STAGE,f))
    # 3) metrics: all runs json/md preserving relative path
    mroot = os.path.join(STAGE,"metrics")
    n=0; nbytes=0
    for dp,dn,fn in os.walk(os.path.join(ROOT,"runs")):
        for f in fn:
            if f.lower().endswith((".json",".md")):
                src=os.path.join(dp,f)
                rel=os.path.relpath(src, os.path.join(ROOT,"runs"))
                dst=os.path.join(mroot,rel)
                os.makedirs(os.path.dirname(dst),exist_ok=True)
                shutil.copy2(src,dst); n+=1
                try: nbytes+=os.path.getsize(src)
                except OSError: pass
    print("metrics copied:", n, "files", human(nbytes))

    # 4) RETAINED_DATA_MANIFEST.tsv (weights/data > 50MB + dataset dir)
    rows=[]
    targets=[]
    for base in ["runs"]:
        for dp,dn,fn in os.walk(os.path.join(ROOT,base)):
            for f in fn:
                if f.lower().endswith((".pt",".npz",".npy")):
                    p=os.path.join(dp,f)
                    try: sz=os.path.getsize(p)
                    except OSError: continue
                    if sz>50*1024*1024:
                        targets.append((p,sz))
    targets.sort(key=lambda x:-x[1])
    print("hashing %d retained weight/data files ..." % len(targets))
    t0=time.time()
    for i,(p,sz) in enumerate(targets):
        try:
            h=sha256(p)
        except OSError:
            h="ERR"
        rows.append(("weight/data", os.path.relpath(p,ROOT), sz, h))
        if (i+1)%10==0: print("  hashed", i+1, "/", len(targets))
    print("hash done in %.1fs" % (time.time()-t0))
    # dataset dir entries (no full hash; count+size)
    ds = [
        ("dataset", "data/qwen_image/images/diffusion_db", None, ""),
        ("dataset", "data/qwen_image/meta/image_captions.jsonl", None, ""),
        ("dataset", "data/prepared", None, ""),
    ]
    mp = os.path.join(REL, "RETAINED_DATA_MANIFEST.tsv")
    with io.open(mp,"w",encoding="utf-8",newline="\n") as f:
        f.write("category\tMB\tpath\tsha256\n")
        for cat,rel,sz,h in rows:
            f.write("%s\t%.1f\t%s\t%s\n" % (cat, sz/1048576.0, rel, h))
        for cat,rel,_,_ in ds:
            p=os.path.join(ROOT,rel.replace("/",os.sep))
            if os.path.isdir(p):
                t,c=tree_size(p)
                f.write("%s\t%.1f\t%s\t(count=%d,files=%d)\n" % (cat, t/1048576.0, rel, c, c))
            elif os.path.exists(p):
                sz=os.path.getsize(p)
                f.write("%s\t%.1f\t%s\t\n" % (cat, sz/1048576.0, rel))
    print("retained manifest:", mp)

    # 5) MANIFEST.sha256 over staging
    man = os.path.join(STAGE,"MANIFEST.sha256")
    cnt=0; tot=0
    with io.open(man,"w",encoding="utf-8",newline="\n") as f:
        for dp,dn,fn in os.walk(STAGE):
            for fnm in sorted(fn):
                if fnm=="MANIFEST.sha256": continue
                p=os.path.join(dp,fnm)
                rel=os.path.relpath(p,STAGE).replace(os.sep,"/")
                try:
                    f.write("%s  %s\n" % (sha256(p), rel)); cnt+=1; tot+=os.path.getsize(p)
                except OSError: pass
    print("MANIFEST.sha256:", cnt, "files", human(tot))

    # 6) RELEASE_NOTES.md
    rt,c_docs = tree_size(os.path.join(STAGE,"docs"))
    notes = """# π-架构 版本收尾归档（research v0.47 / close-out v0.48）

生成时间：2026-11-29（Asia/Shanghai）

## 这是什么
π-架构小规模验证项目的**结果类归档包**。包含全部文档、实验指标 JSON/MD、图表，以及全量 SHA256 清单。
**不含**大权重与原始数据集——它们保留在 `D:\\Pi` 原处，清单见同目录 `RETAINED_DATA_MANIFEST.tsv`。

## 包内容
- `docs/`：文档全集（00–88，含已合并的「预注册+结果」稿）+ `assets/` 图表
- `metrics/`：`runs/` 下全部指标 JSON/MD（证据索引、评估、汇总、清单等，{nmetrics} 个）
- `MANIFEST.sha256`：本包内每个文件的 SHA256
- `README.md` / `requirements-cloud.txt`

## 版本收尾做了什么（v0.48，不改研究结论）
- **Docs 合并**：10 组「预注册+结果」成对合并为单篇（63/64、66/67、68/69、70/71、72/73、76/77、78/79、80/81、82/83、86/87/88），docs md 92→82，链接 0 失效。
- **数据清理**：删除冗余 tar 20.5GB、smoke/bench/probe/diag 临时目录 19.4GB、.cache 4.1GB、crash_dumps、根目录临时文件；按 run 保留 model_best.pt（删 ckpt/model 副本 50.2GB）。共释放 ~93GB（D 盘 137→230GB）。
- **归档**：本压缩包 + `RETAINED_DATA_MANIFEST.tsv`（大权重/数据集路径·体积·SHA256）+ `cleanup_manifest.tsv`（删除明细）。

## 关键留存权重（详见 RETAINED_DATA_MANIFEST.tsv）
- Scale-1：`runs/scale/cloud/pi_327m_s0/model_best.pt`（π 327M）、`runs/scale/cloud/dit_314m_s0/model_best.pt`（DiT 314M）
- M3：`runs/m3/cloud/pi_v2a_L_*_s0/model_best.pt`
- M3b：`runs/m3b/cloud/dit_D1/D2_*/model_best.pt`
- Step1：`runs/genfloor/dit_p2_s0/model_best.pt`
- 消融：`runs/_qwen15k/*/model_best.pt`、`runs/_phase0/*/model_best.pt`
- 数据：`data/qwen_image/images/diffusion_db/`（15,450 图）、`runs/real/qwen15k/text_emb.npz`

## 校验方式
```powershell
cd D:\\Pi\\_release\\Pi_v0.47_release
# Windows 无 sha256sum，可用 certutil 或 PowerShell Get-FileHash 逐行核对 MANIFEST.sha256
```
""".format(nmetrics=n)
    with io.open(os.path.join(STAGE,"RELEASE_NOTES.md"),"w",encoding="utf-8",newline="\n") as f:
        f.write(notes)
    # rewrite MANIFEST to include RELEASE_NOTES
    with io.open(man,"a",encoding="utf-8",newline="\n") as f:
        f.write("%s  RELEASE_NOTES.md\n" % sha256(os.path.join(STAGE,"RELEASE_NOTES.md")))

    # copy retained manifest into staging too (so it travels with zip)
    shutil.copy2(mp, os.path.join(STAGE,"RETAINED_DATA_MANIFEST.tsv"))
    with io.open(man,"a",encoding="utf-8",newline="\n") as f:
        f.write("%s  RETAINED_DATA_MANIFEST.tsv\n" % sha256(mp))

    # 7) zip
    print("zipping ...")
    if os.path.exists(ZIP): os.remove(ZIP)
    shutil.make_archive(ZIP[:-4], "zip", REL, "Pi_v0.47_release")
    zs=os.path.getsize(ZIP)
    print("ZIP:", ZIP, human(zs))

if __name__=="__main__":
    main()
