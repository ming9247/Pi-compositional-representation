import io, os, sys
ROOT = r"D:\Pi"
def patch(path, reps):
    p = os.path.join(ROOT, path); s = io.open(p, encoding="utf-8").read()
    for old, new in reps:
        if old not in s:
            print("!! NOT FOUND", path, repr(old[:70])); sys.exit(1)
        s = s.replace(old, new, 1)
    io.open(p, "w", encoding="utf-8").write(s); print("patched", path, len(reps))

d83 = [
 ("评审异质性大，建议扩评审/校准后复核。**不宣称架构优劣。**",
  "按用户确认以本 5 人定稿、**不再扩样**；**差异主要在人像**（与 §10 latent 人像最分化 0.708<0.813 + `portrait_compare` 一致）。**不宣称架构优劣。**"),
 ("- **判据（≥50%）**：**π NOT-USABLE（37.5%）**；**DiT USABLE（53.8%，勉强）**。",
  "- **判据（≥50%）**：**π NOT-USABLE（37.5%）**；**DiT USABLE（53.8%，勉强）**。\n\n![Scale-1 blind verdict](assets/paper/fig_scale1_blind_verdict.png)\n*左：每评审 π vs DiT（5/5 DiT≥π）；右：合并率±Wilson；红虚线=50% 门。*"),
 ("- 下一步：(a) 扩评审人数/校准（异质性大）出更稳 verdict；(b) 数据×参数继续放大或换 512²（见 docs/86）；(c) 若要 KID-vs-step 重跑快照采样（修 D6）。",
  "- 下一步：(a) 结论定稿：**DiT 略优、差异主要在人像**（不再扩样）；(b) 数据×参数继续放大或换 512²（见 docs/86）；(c) 若要 KID-vs-step 重跑快照采样（修 D6）。"),
]
d84 = [
 ("异质性大，需扩样复核。", "按用户确认以此定稿：**DiT 略优、差异主要在人像**（与 latent 人像分化一致），不再扩样。"),
 ("（依赖 1 名宽松评审）", "（依赖 1 名宽松评审；**差异主要在人像**，与 latent 一致）"),
]
d85 = [
 ("5. Scale-1 human blind review done (5 raters): per-caption π 37.5% vs DiT 53.8%; large rater heterogeneity (one lenient rater; excluding it both <50%); single panel — needs expansion/calibration.",
  "5. Scale-1 human blind review done (5 raters, final per user): per-caption π 37.5% vs DiT 53.8%; DiT slightly better, mainly on portraits (consistent with §6.5 latent alignment); large rater heterogeneity (one lenient rater; excluding it both <50%)."),
 ("so the DiT pass is fragile. Artifacts: `runs/scale/cloud/blind/scale1_blind_review.html`, `.../scale1_verdict.json`.",
  "so the DiT pass is fragile. The DiT>π gap concentrates on **portrait** captions, matching §6.5 (portrait paired latent 0.708 < non-portrait 0.813). Artifacts: `runs/scale/cloud/blind/scale1_blind_review.html`, `.../scale1_verdict.json`.\n\n![Scale-1 blind verdict](../docs/assets/paper/fig_scale1_blind_verdict.png)"),
]
patch(r"docs\83_放大训练结果.md", d83)
patch(r"docs\84_技术报告_v2_全量结果.md", d84)
patch(r"docs\85_Workshop_Draft_v0.1.md", d85)
print("done")
