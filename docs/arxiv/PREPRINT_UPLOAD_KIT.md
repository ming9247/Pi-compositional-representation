# 预印本占坑 · 上传工具包（零预算 / 免背书优先）

> 目标：用**免费、公开、有 DOI**的渠道给 Pi 论文 v4 建立可引用时间戳。
> 首选 **TechRxiv**（免背书、cs.CV 契合），备份 **OSF Preprints** / **Zenodo**；arXiv 待拿到个人背书后再补。
> 所有字段可直接复制粘贴；`[ ]` 内为待填。

---

## 0. 上传前（一次性）

- [ ] 把 `docs/arxiv/main.tex` + `figures/` 上传 **Overleaf 免费版**，pdfLaTeX 编译两遍 → 得到正式 PDF（**不要**用 `Pi_paper_v4_preview.pdf`，那是 Markdown 预览稿）。
- [ ] 定稿作者信息：真实姓名 / 单位 / 邮箱；有合作者就列全。
- [ ] 选 license：建议 **CC BY 4.0**（允许引用转载，最省事）。
- [ ] 记下本稿版本号：`v4`（后续改动升 v4.1 / v5，DOI 用版本区分）。

---

## 1. TechRxiv（首选，免背书）

网址：https://www.techrxiv.org  → 注册（可用邮箱/ORCID）→ "Submit" → 选 **Preprint**。

| 字段 | 填入内容 |
|---|---|
| Title | What Makes an Image Representation Compositional? A Controlled Study with Honest Negatives, a Resolution-to-Factorization Story, and a Real-Domain Floor Probe |
| Authors | [真实作者，按贡献排序] |
| Affiliation | [学校/院系] |
| Subject / Category | Computer Science → Computer Vision and Pattern Recognition (cs.CV) |
| Keywords | compositional generalization; text-to-image; image representation; tokenization; systematicity; negative results; controlled study |
| License | CC BY 4.0 |
| Abstract | 直接用 `docs/arxiv/abstract.txt` 全文 |

注意：TechRxiv 是**编辑筛查**（非同行评审），一般几天内上线；被拒多为“格式/重复/非学术”，按提示改即可。

---

## 2. OSF Preprints（备份，免背书）

网址：https://osf.io/preprints  → 新建 Preprint → 选社区（如 "OSF Preprints" 或 "arXiv.org 之外的通用社区"）→ 上传同一 PDF。
字段与上面一致；OSF 免费、给 DOI、可版本化。若 TechRxiv 审核久，可先用 OSF 占坑。

---

## 3. Zenodo（代码/仓库时间戳，强烈建议）

做法：
1. GitHub 仓库设置里启用 **Zenodo 集成**（Settings → Integrations → Zenodo）。
2. 打一个 release，如 `v0.47-paper-v4`，填 `RELEASE_NOTES.md`。
3. Zenodo 自动生成**软件 DOI**；另可上传论文 PDF 建一个 **paper 记录**，得到**论文 DOI**。
4. 论文里引用“版本 DOI”，GitHub README 顶部放 `CITATION.cff` + DOI。

好处：代码与论文时间戳互相印证，审稿/答辩时说服力更强。

---

## 4. arXiv 个人背书邮件模板（拿到背书后再用）

> 适用：你没有任何 arXiv 收录论文、机构邮箱也不够时（2026-01-21 新政）。
> 找谁：① 你上过课/做过项目的老师；② 你引用过的同方向论文的通讯作者；③ 实习单位研究员；④ 在 cs.CV 发过文的师兄师姐/合作者。

主题：Request for arXiv endorsement (cs.CV) — undergraduate first-author preprint

```
Dear Prof. [Name],

I am [Your Name], an undergraduate at [Institution]. I have written a controlled
study on compositional generalization in text-to-image representation learning
(title below) and would like to submit it to arXiv (cs.CV) as a preprint.

As a first-time submitter I need a personal endorsement from an established
arXiv author in the cs.CV endorsement domain. Would you be willing to endorse
me? The endorsement only requires you to confirm I am a legitimate researcher;
it does not imply you agree with or are responsible for the content.

Title: What Makes an Image Representation Compositional? ...
Abstract: (粘贴 abstract.txt 前 150 词)
PDF: [TechRxiv/OSF 链接]
Code: [GitHub 链接]

If you are not able to endorse, I completely understand, and I would be grateful
for any suggestion of someone who might.

Best regards,
[Your Name]
[Institution / Email]
```

> 提示：一次只问 1–2 位、附上可点的 PDF 链接、正文控制在 200 词内，回复率最高。

---

## 5. 如果以后想要“零成本 + 真同行评审”

投 **TMLR**（https://jmlr.org/tmlr/）：无投稿费/无版面费、滚动投稿、任意篇幅、双盲；录取标准是“证据是否支持结论 + 对部分读者是否有兴趣”，明确**不因缺 SOTA / 不够 novel 拒稿**（https://jmlr.org/tmlr/acceptance-criteria.html）。这正是本文的定位。需要 OpenReview 账号，不需要导师。

---

## 6. 一句话提醒

预印本（TechRxiv/OSF/Zenodo）只是**公开时间戳**，不是“已发表论文”。若用于保研/毕业/评奖，请先确认你校是否认可预印本；不认可则需走 TMLR（免费）或 CCF-C 会议/中文核心（多需注册费或基金）。
