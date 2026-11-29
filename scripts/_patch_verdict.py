"""把 Scale-1 人工盲评正式 verdict 注入 docs/84 与 docs/85（精确字符串，修正后）。"""
import io, os, sys

ROOT = r"D:\Pi"
def patch(path, reps):
    p = os.path.join(ROOT, path)
    s = io.open(p, encoding="utf-8").read()
    for old, new in reps:
        if old not in s:
            print("!! NOT FOUND in", path, "->", repr(old[:70])); sys.exit(1)
        s = s.replace(old, new, 1)
    io.open(p, "w", encoding="utf-8").write(s)
    print("patched", path, "reps", len(reps))

d84 = [
 ("> 所有数字以原始 JSON 为准；证据索引扩展为 **E1–E20**（见 §10）。不主张 SOTA；不主张 π 在真实照片域优于 DiT。",
  "> 所有数字以原始 JSON 为准；证据索引扩展为 **E1–E21**（见 §10）。不主张 SOTA；不主张 π 在真实照片域优于 DiT。\n> **更新（2026-11-29，人工盲评正式）**：Scale-1 per-caption 合并 **π 37.5%（30/80）❌ / DiT 53.8%（43/80）✅（勉强；4 名严格评审下均 <50%）**；DiT 在 5/5 评审 ≥π（sign p=0.0625，弱显著）。证据 **E21**；详见 docs/83 §11。"),
 ("| 目视可辨认度 | **清晰可辨（构图干净）** | **清晰可辨（人脸更锐，个别行文字伪影）** |",
  "| 目视可辨认度 | **清晰可辨（构图干净）** | **清晰可辨（人脸更锐，个别行文字伪影）** |\n| **人工盲评 per-caption 合并（5人）** | **37.5%（30/80）❌** | **53.8%（43/80）✅（勉强）** |"),
 ("**可用地板信号**：两臂在 30k/327M/80k 档均产出**逐张可辨认**图像（狐狸骑士、汽车、肖像、鲸、舞者、街景、青蛙、日落…），相比 M2/M3（人评 0–37.5%）显著跃升（π 网格 `runs/scale/cloud/extracted/samples/pi_327m/grid.png`，DiT 网格 `.../dit_314m/grid.png`）。**人工盲评待评审**（拼图 `.../blind/{arm}/blind_sheet.png`）。",
  "**可辨度（作者目视 vs 人评）**：作者目视两臂多为逐张可辨认（网格 `runs/scale/cloud/extracted/samples/pi_327m/grid.png`、`.../dit_314m/grid.png`）；但 **5 人正式盲评更严：per-caption 合并 π 37.5% 未过、DiT 53.8% 勉强过 50% 门（依赖 1 名宽松评审；4 严格评审下 π 23.4%/DiT 42.2% 均<50%）**；DiT 5/5 评审≥π。结论：**DiT 略优、仅勉强触边；π 未达；非“两臂都可用”**。"),
 ('5. **人工盲评未做**（拼图已生成待评审）；"可辨认"为本报告目视预判。',
  "5. **人工盲评已完成（5 人，2026-11-29）**：per-caption 合并 π 37.5%❌ / DiT 53.8%✅（勉强，依赖 1 名宽松评审；4 严格评审下均<50%）；异质性大，需扩样复核。"),
 ('- **规模放大（Scale-1）**：30k/327M/80k 跨过定性"可用"地板；π-327M 需 lr≈5e-5；π↔DiT 函数高度同源（0.79）而人像最分化；val-loss 与感知分叉。',
  "- **规模放大（Scale-1）**：30k/327M/80k 相较旧档明显改善；**5 人盲评 per-caption 合并 π 37.5% 未过、DiT 53.8% 勉强过（依赖 1 名宽松评审）**；π-327M 需 lr≈5e-5；π↔DiT 高度同源（0.79）而人像最分化；val-loss 与感知/人评分叉。"),
 ("runs/scale/cloud/sharpness_pi_vs_dit.json、portrait_compare_pi_vs_dit.png |",
  "runs/scale/cloud/sharpness_pi_vs_dit.json、portrait_compare_pi_vs_dit.png |\n| **E21** | **Scale-1 人工盲评正式 verdict** | per-caption 合并 π 37.5%（30/80, Wilson[27.7,48.5]）❌ / DiT 53.8%（43/80,[42.9,64.3]）✅；DiT 5/5 评审≥π（sign p=0.0625）；4 严格评审下均<50% | runs/scale/cloud/blind/scale1_verdict.json、runs/scale/cloud/blind/scale1_blind_review.html |"),
 ("## 10. 证据索引（E1–E20）", "## 10. 证据索引（E1–E21）"),
]

d85 = [
 ("We contribute a pre-registration + de-duplication + memorization-control + frozen-blind-review protocol. We do **not** claim state-of-the-art or architectural superiority.",
  "In a 5-rater blind review, per-caption discernibility is **37.5% for π (30/80) vs 53.8% for DiT (43/80)** — DiT only marginally clears the 50% gate (and falls below it if one lenient rater is excluded), while DiT ≥ π on all 5 raters (sign test p=0.0625). We contribute a pre-registration + de-duplication + memorization-control + frozen-blind-review protocol. We do **not** claim state-of-the-art or architectural superiority."),
 ("Formal human blind review is pending (frozen sheets: `runs/scale/cloud/extracted/blind/{pi_327m,dit_314m}/blind_sheet.png`).",
  "**Formal 5-rater blind review (2026-11-29):** per-caption pooled **π 37.5% (30/80, Wilson [27.7,48.5]) vs DiT 53.8% (43/80, [42.9,64.3])** → **DiT marginally USABLE, π NOT**; DiT ≥ π on all 5 raters (paired +2.6 caps ≈ +16pp; sign test p=0.0625). Rater heterogeneity is large (one lenient rater; **excluding it → π 23.4%, DiT 42.2%, both <50%**), so the DiT pass is fragile. Artifacts: `runs/scale/cloud/blind/scale1_blind_review.html`, `.../scale1_verdict.json`."),
 ("5. Scale-1 human blind review is pending; \"discernible\" here is the authors' visual pre-judgment.",
  "5. Scale-1 human blind review done (5 raters): per-caption π 37.5% vs DiT 53.8%; large rater heterogeneity (one lenient rater; excluding it both <50%); single panel — needs expansion/calibration."),
]

patch(r"docs\84_技术报告_v2_全量结果.md", d84)
patch(r"docs\85_Workshop_Draft_v0.1.md", d85)
print("done")
