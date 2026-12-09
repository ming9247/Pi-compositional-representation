# arXiv 发稿包 · Pi 论文 v4

本目录是 **arXiv 预印本**的完整投稿材料（与 `docs/115_论文定稿_v4_arXiv.md` 同源）。

## 1. 目录内容

| 文件 | 作用 |
|---|---|
| `main.tex` | 正文 LaTeX 源（`article` 类，`pdflatex` 可直接编译；Overleaf 亦可） |
| `figures/` | 9 张正文图（`fig1`–`fig9`，见 §3） |
| `abstract.txt` | 纯文本摘要（粘贴到 arXiv 表单用） |
| `Pi_paper_v4_preview.pdf` | 由本 Markdown 渲染的**排版预览**（非 LaTeX 编译产物，仅供校对版式；最终以 `main.tex` 编译为准） |

## 2. 如何构建 PDF

**方式 A（推荐，Overleaf）**：把 `main.tex` + `figures/` 打包为 zip 上传 Overleaf，选 pdfLaTeX 编译。
**方式 B（本地，需 TeX Live / MiKTeX）**：
```bash
pdflatex main.tex
pdflatex main.tex          # 第二遍解析交叉引用
```
> 本机当前**未安装 LaTeX**（pandoc/pdflatex 均无），故用 Chrome 渲染 Markdown 版出预览 PDF。正式投稿前请在装有 TeX 的环境编译 `main.tex` 核对。

## 3. 图表清单（`figures/`）

| 文件 | 对应正文 | 来源 |
|---|---|---|
| `fig1_arch.png` | Fig.1 架构示意 | `docs/assets/paper/fig_pi_v3_arch.png` |
| `fig2_shape_source.png` | Fig.2 shape-source 消融 | `runs/shape_source/fig_shape_source.png` |
| `fig3_cliff.png` | Fig.3 分辨率-保真 cliff | `runs/pi_transfer_diag/fig_pi_transfer.png` |
| `fig4_refiner.png` | Fig.4 解码端重建 vs 生成 | `runs/griddecode_diag/refiner_compare_128.png` |
| `fig5_fidelity_vs_g2.png` | Fig.5 保真 vs 组合主图 | `runs/griddecode_diag/routeB_fidelity_vs_G2.png` |
| `fig6_mo2_g2.png` | Fig.6 mo2 G2 | `docs/assets/paper/fig_mo2_g2.png` |
| `fig7_factor_control.png` | Fig.7 因子空间控制 | `runs/griddecode_diag/factor_guidance_128.png` |
| `fig8_step1_blind.png` | Fig.8 Step-1 盲评 | `docs/assets/paper/fig_step1_blind.png` |
| `fig9_scale1_blind.png` | Fig.9 Scale-1 盲评 | `docs/assets/paper/fig_scale1_blind_verdict.png` |

## 4. arXiv 提交元数据（上传前填写）

- **Title**：What Makes an Image Representation Compositional? A Controlled Study with Honest Negatives, a Resolution-to-Factorization Story, and a Real-Domain Floor Probe
- **Authors / Affiliation**：[填写真实作者与单位]（`main.tex` 与 `docs/115` 中为 `[TBD]` 占位）
- **Primary category**：cs.CV（可加 cs.LG）
- **License**：建议 `arXiv non-exclusive` 或 `CC BY 4.0`（按期刊政策定）
- **Comments**：Preprint. Controlled study; ~9 figures; supplementary narrative in repo.
- **Abstract**：见 `abstract.txt`

## 5. 上传前检查（Checklist）

- [ ] 作者/单位/致谢/算力声明/数据许可占位替换为真实信息（`main.tex` §Acknowledgments、§Compute & Data Statement）。
- [ ] 在装 TeX 的环境编译 `main.tex` 两遍，确认 0 error、图/引用正常、页数合理。
- [ ] 核对 §4 所有数字与 `docs/115` Appendix A 一致（generation G2 vs round-trip G2 已分开标注）。
- [ ] 确认 9 张图分辨率清晰（图已随包）。
- [ ] 选择 arXiv 分类与 license。
- [ ] （可选）补 512² 与生成端槽数扫描后再升 v2。

> 数字口径：本包与 `docs/115` 一致，均以 `runs/` 原始 JSON 为准（2026-12-09 已逐条核对）。
