# Zenodo 论文记录（Preprint）· 上传清单

> 平台：https://zenodo.org （CERN 公共存档库；免费、免背书、给 DOI `10.5281/zenodo.…`）
> 类型：**Publication → Preprint**（论文预印本）
> 稿件：`docs/arxiv/Pi_v4_overleaf.pdf`（16 页）

## 为什么用 Zenodo
Preprints.org 是"编辑筛查"直接拒（体量/范围原因，不给理由），不代表论文质量。Zenodo 免费、即时给 DOI、有时间戳，且与我们的**代码 DOI 同一平台、可互链**，最适合"论文 ↔ 代码互相印证"。

## 记录 A：论文（本清单）
字段：
- **Upload type**：Publication
- **Publication type / subtype**：Preprint
- **Title**：What Makes an Image Representation Compositional? A Controlled Study with Honest Negatives, a Resolution-to-Factorization Story, and a Real-Domain Floor Probe
- **Creators（作者）**：Zhutong — School of Materials Science and Engineering, Hunan University of Science and Technology
- **Description（摘要）**：用 `docs/arxiv/abstract.txt` 全文
- **Keywords**：compositional generalization; text-to-image; image representation; tokenization; systematicity; negative results; controlled study
- **License**：CC BY 4.0
- **Language**：English
- **Publication date**：2026-12-11
- **Related identifiers**：
  - isSupplementedBy → https://github.com/ming9247/Pi-compositional-representation （software）
  - （拿到代码 DOI 后）references → 代码 DOI
- **File**：Pi_v4_overleaf.pdf

## 记录 B：代码（GitHub release 自动生成，或单独上传）
- 方式 1（推荐）：在 Zenodo → Settings → GitHub 打开仓库开关 → 打 release → 自动生成**代码 DOI**。
- 方式 2：手动 New upload → Software → 关联 GitHub 仓库 URL。

## 两种做法
### A. 我用 Zenodo API 直接做（推荐，省事）
需要你提供一个 **Zenodo 个人访问令牌**（Personal Access Token），权限勾 **`deposit:write`** + **`deposit:actions`**。
生成地址：https://zenodo.org/account/settings/applications/tokens/new/
⚠️ 令牌会短暂用于上传，完成后请立即 **撤销**。

### B. 你自己网页操作
1. 打开 https://zenodo.org → 右上 **New upload**（或 Upload）。
2. 按上面字段逐项填写，上传 `Pi_v4_overleaf.pdf`。
3. 点 **Publish**（发布后 DOI 立即生成、不可改，务必确认信息无误）。
4. 复制页面上的 **DOI** 发我。

## 拿到论文 DOI 之后我做什么
写进 `README.md` 顶部 + `CITATION.cff`（preferred-citation）→ 打 GitHub release 生成代码 DOI → 把代码 DOI 回填论文记录（related identifiers）与 README，论文↔代码互链闭环。
