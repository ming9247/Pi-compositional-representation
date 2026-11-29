"""生成 runs/paper/evidence_index.json：E1–E20 -> 证据文件路径/大小/SHA256 + 文档引用。
大文件(>50MB)只记 size、跳过哈希。缺失文件 exists=false（诚实记录）。"""
import glob
import hashlib
import json
import os
from datetime import datetime

ROOT = r"D:\Pi"
OUT = os.path.join(ROOT, "runs", "paper", "evidence_index.json")
os.makedirs(os.path.dirname(OUT), exist_ok=True)
MAX_HASH = 50 * 1024 * 1024

# (id, description, key_numbers, [artifact globs relative to ROOT], [docs])
E = [
    ("E1", "mo2 主结果（5 seeds 5 arms）", "pi G2 0.615 vs 0.137/0.049/0.329/0.284; Holm all pass",
     ["runs/p3/final_stats.json", "runs/p3/final_summary.png", "runs/p2/b2_64_eval/summary.json",
      "runs/p2/b2_32f_eval/summary.json", "runs/p2/tvae_eval/summary.json", "runs/p2/t1d_eval/summary.json"],
     ["docs/27_π组合优势_证据节.md", "docs/28_补完清单执行结果.md"]),
    ("E2", "mo2 解码器/token 数控制", "clean 32-tok AE roundtrip 1.00, G2 0.049; pi 32x20",
     ["runs/p2/b2t32_ae_check.json", "runs/p2/b2_32f_eval/summary.json"], ["docs/27_π组合优势_证据节.md"]),
    ("E3", "重建-组合反相关", "roundtrip pi~0.08 < patch32 0.30 < patch64 0.95; G2 reversed",
     [], ["docs/27_π组合优势_证据节.md"]),
    ("E4", "Step1 训练事实", "50k/50k; best 34k val 0.9223",
     ["runs/genfloor/dit_p2_s0/status.json", "runs/genfloor/dit_p2_s0/val_loss.csv", "runs/genfloor/dit_p2_s0/loss.csv"],
     ["docs/56_Step1_patch2_DiT_结果.md"]),
    ("E5", "Step1 R", "R 0.6582 CI[0.609,0.707]; baseline 0.148",
     ["runs/genfloor/dit_p2_s0/step1_verdict.json"], ["docs/56_Step1_patch2_DiT_结果.md"]),
    ("E6", "Step1 人工盲评", "111/oh/zzy/张三 17.19/92.19/89.06/1.56% -> FAIL",
     ["runs/genfloor/dit_p2_s0/step1_verdict.json", "runs/genfloor/dit_p2_s0/blind/blind_scores_human.csv"],
     ["docs/56_Step1_patch2_DiT_结果.md"]),
    ("E7", "用户目视复核", "three classes; almost no good images",
     ["runs/genfloor/dit_p2_s0/blind/review_audit.json"], ["docs/59_Step1_负结果与方法学收口.md"]),
    ("E8", "评审审计", "4 raters 128/128; kappa artifacts",
     ["runs/genfloor/dit_p2_s0/blind/review_audit.json"], ["docs/58_Step1人工盲评后_下一步计划.md"]),
    ("E9", "旧数据记忆化负结果", "2430->1529 unique; val 149 leak; 81 real-holdout 7.34-16.51 vs Gaussian 1.41",
     ["runs/_review47/text_sensitivity_pi10.json"], ["docs/43_架构下一步路线图.md"]),
    ("E10", "NN 记忆化距离", "0.052/0.057 vs real 1.25", [], ["docs/43_架构下一步路线图.md"]),
    ("E11", "其他 NO-GO 背景", "C2 24.264dB; F1 R 0.128/0.159<0.30; CFG/x-pred/REPA only raise R",
     ["runs/c2_go_no_go/summary.json", "runs/setgen_prep/summary.json"], ["docs/50_C2重建GoNoGo_结果.md", "docs/52_NO-GO分支_本地准备结果.md", "docs/53_生成地板前置筛查_预注册.md"]),
    ("E12", "P1 tokenizer 因子化", "A3 S-mask heldout 0.915; T3 1-seed G2 0.900",
     ["runs/factorization/summary_p1.json"], ["docs/67_形状颜色因子化tokenizer_结果.md"]),
    ("E13", "A2-CB 修复", "heldout 0.155->0.970; hue probe 0.745->0.075",
     ["runs/factorization/evals/a2cb/eval.json"], ["docs/71_形状颜色因子化A2修复_结果.md"]),
    ("E14", "P2 文本路由", "GEN-2 5-seed G2 0.970",
     ["runs/gen_improve/summary_p2.json"], ["docs/69_Generator条件分离与对象绑定_结果.md"]),
    ("E15", "P3 C-FAIL", "piG0 0.985 vs T-VAE 0.970, delta +0.015",
     ["runs/pi_adapt/evals/piG0_s0/eval.json", "runs/pi_adapt/evals/piG0_s1/eval.json"], ["docs/73_Pi生成器适配_结果.md"]),
    ("E16", "M2 本地门", "A-1 PASS 27.447dB; Q-B 0/16 FAIL",
     ["runs/m2/vae_recon_256.json", "runs/m2/qb/samples/pi_v2a/metrics.json"], ["docs/77_M2_本地过门_结果.md"]),
    ("E17", "Scale-1 训练", "pi(lr5e-5) 80k val 0.908; DiT 80k best 0.923@62k; pi lr1e-4 diverges after 28k",
     ["runs/scale/cloud/pi_327m_s0/val_loss.csv", "runs/scale/cloud/dit_314m_s0/val_loss.csv",
      "runs/scale/cloud/train.log", "runs/scale/cloud/pi_327m_s0/model_best.pt", "runs/scale/cloud/dit_314m_s0/model_best.pt",
      "runs/scale/cloud/pi_327m_lr1e4_best.pt"],
     ["docs/83_放大训练结果.md"]),
    ("E18", "Scale-1 采样指标", "R pi1.115/Dit1.281; KID pi0.309/Dit0.202; CLIP 0.215/0.232; div 0.136/0.162",
     ["runs/scale/cloud/kid_final.json", "runs/scale/cloud/extracted/samples/pi_327m/metrics.json",
      "runs/scale/cloud/extracted/samples/dit_314m/metrics.json",
      "runs/scale/cloud/extracted/samples/pi_327m/grid.png", "runs/scale/cloud/extracted/samples/dit_314m/grid.png",
      "runs/scale/cloud/extracted/blind/pi_327m/blind_sheet.png", "runs/scale/cloud/extracted/blind/dit_314m/blind_sheet.png"],
     ["docs/83_放大训练结果.md"]),
    ("E19", "pi vs DiT latent 重合", "paired 0.794 (token-mean 0.961); portrait 0.708 < non 0.813; pixel cos 0.916/pearson 0.713",
     ["runs/scale/cloud/latent_overlap_pi_vs_dit.json", "runs/scale/cloud/pixel_overlap_pi_vs_dit.json"],
     ["docs/83_放大训练结果.md", "docs/84_技术报告_v2_全量结果.md"]),
    ("E20", "人像重影/清晰度", "pi HF 0.398>DiT0.384; pi portrait sharp 0.0114<<non 0.0166",
     ["runs/scale/cloud/sharpness_pi_vs_dit.json", "runs/scale/cloud/portrait_compare_pi_vs_dit.png"],
     ["docs/83_放大训练结果.md"]),
    ("E21", "Scale-1 人工盲评正式 verdict", "per-caption pooled pi 37.5%(30/80) NOT / DiT 53.8%(43/80) USABLE(marginal); DiT>=pi on 5/5 raters, sign p=0.0625; 4 strict raters both<50%",
     ["runs/scale/cloud/blind/scale1_verdict.json", "runs/scale/cloud/blind/scale1_blind_review.html", "runs/scale/cloud/blind/README_SCALE1_BLIND.md"],
     ["docs/83_放大训练结果.md", "docs/84_技术报告_v2_全量结果.md", "docs/85_Workshop_Draft_v0.1.md"]),
]


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def resolve(pat):
    full = os.path.join(ROOT, pat)
    if any(c in pat for c in "*?["):
        return sorted(glob.glob(full, recursive=True))
    return [full] if os.path.exists(full) else []


entries = []
for eid, desc, nums, arts, docs in E:
    rec = {"id": eid, "description": desc, "key_numbers": nums, "artifacts": [], "docs": []}
    for pat in arts:
        for p in resolve(pat):
            rel = os.path.relpath(p, ROOT).replace("\\", "/")
            item = {"path": rel, "exists": True, "size": os.path.getsize(p)}
            if item["size"] <= MAX_HASH:
                try:
                    item["sha256"] = sha256(p)
                except Exception as ex:
                    item["sha256"] = None; item["note"] = str(ex)
            else:
                item["sha256"] = None; item["note"] = "skipped_large(>50MB)"
            rec["artifacts"].append(item)
        if not resolve(pat):
            rec["artifacts"].append({"path": pat.replace("\\", "/"), "exists": False, "note": "not found locally"})
    for dp in docs:
        full = os.path.join(ROOT, dp)
        if os.path.exists(full):
            rec["docs"].append({"path": dp.replace("\\", "/"), "sha256": sha256(full)})
        else:
            rec["docs"].append({"path": dp.replace("\\", "/"), "exists": False})
    entries.append(rec)

idx = {"schema": "pi-evidence-index/v1", "project": "pi-architecture", "generated_at": datetime.now().astimezone().isoformat(),
       "n_entries": len(entries), "max_hash_bytes": MAX_HASH, "entries": entries}
json.dump(idx, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
miss = sum(1 for e in entries for a in e["artifacts"] if not a.get("exists", True))
print(f"wrote {OUT}; entries={len(entries)}; missing_artifact_globs={miss}")
for e in entries:
    ok = sum(1 for a in e["artifacts"] if a.get("exists"))
    print(f"  {e['id']}: artifacts_ok={ok} docs={len(e['docs'])}")
