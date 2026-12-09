# Preprints.org 投稿信息表 · Pi 论文 v4

> 平台：https://www.preprints.org （MDPI 运营；**免费、免背书、给 DOI**，DOI 前缀 `10.20944/preprints2026…`）
> 稿件：`docs/arxiv/Pi_v4_overleaf.pdf`（16 页，Overleaf / pdfLaTeX 正式编译稿）

## 一、提交步骤
1. 打开 https://www.preprints.org → 右上角 **Register / Login**（邮箱注册即可，建议顺手绑定 ORCID）。
2. 完成邮箱验证 → 点 **Submit a Preprint**。
3. 按下表逐项填写，并上传 PDF（`Pi_v4_overleaf.pdf`）。
4. 选学科、许可（**CC BY 4.0**），勾选"非一稿多投 / 作者同意 / 无利益冲突"等声明 → 提交。
5. 编辑筛查约 **1–3 个工作日**；通过后分配 DOI（形如 `10.20944/preprints2026xxxx.xxxxx.v1`）。**把 DOI 发我**，我走后续回填。

## 二、表单字段（直接复制）
- **Title**：What Makes an Image Representation Compositional? A Controlled Study with Honest Negatives, a Resolution-to-Factorization Story, and a Real-Domain Floor Probe
- **Authors / Affiliation**：Zhutong — School of Materials Science and Engineering, Hunan University of Science and Technology
- **Corresponding author**：Zhutong — 3299393845@qq.com
- **ORCID**：（如有则填，没有可留空）
- **Subject / Category**：Computer Science and Mathematics → Computer Science（若列表里有 Artificial Intelligence / Computer Vision 子类，选最近的；没有就选 Computer Science 通用）
- **Keywords**：compositional generalization; text-to-image; image representation; tokenization; systematicity; negative results; controlled study
- **License**：CC BY 4.0
- **Manuscript file**：Pi_v4_overleaf.pdf
- **Funding**：none（This work received no external funding.）
- **Conflict of interest**：none
- **Data / Code availability**：https://github.com/ming9247/Pi-compositional-representation

## 三、摘要（完整版，363 词）
We study what drives compositional generalization in text-to-image generation under compute budgets orders of magnitude smaller than large systems, holding data, generator, capacity and hyper-parameters fixed while varying only the image representation and its factorization. We report a coherent positive picture and several honest negatives. (i) Factorization, not the encoder input, solves controlled systematicity: a factorized shape/color decoder (S*C+(1-S)*B) reaches near-ceiling held-out accuracy (G2 ~ 0.98-1.0), even when the shape branch sees raw color channels rather than an oracle mask. (ii) The function-primitive ("pi") advantage is 64x64-local and does not transfer: pi leads at 64x64 (G2 0.615) but a smooth, low-pass function-primitive decoder has a resolution-fidelity cliff (recon 44.9/27.2/19.3 dB at 64/128/256), unfixable by cheap capacity, and pi falls to G2 0.168 at 128x128. (iii) Tiling is a fidelity repair, not a compositional lever: tiling with a transformer rescues pi (G2 0.607/0.675 at 128/256), but per-tile tokenizers face a crop-diversity x fixed-slot capacity ceiling (~21->27 dB), and tiling breaks a factorized tokenizer. (iv) Decode-side repair is a reconstruction artifact: overlapped tiling plus a GT-supervised conv refiner restores reconstruction to 43.5/43.8 dB, yet on generated images it degrades composition (generation G2 0.615->0.420). (v) The real lever is a global (non-tiled), explicitly factorized representation: at 128x128, high-frequency conv representations break the fidelity cliff (45 dB) but fail composition (G2 0.02/0.44), whereas a factorized A2-CB reaches generation G2 ~ 0.99 at only 37.5 dB -- fidelity is not composition; factorization is. (vi) Capacity is not the bottleneck (32 slots suffice; more slots add <= +0.05 G2) and 512x512 is blocked by an 8 GB VRAM wall (256x256 is our validated ceiling). (vii) Composition lives in factor space and is controllable: swapping shape/color factors synthesizes unseen (counter) combinations (shape-acc 0.94 real / 0.97 generated), and a single-pass subspace-CFG sampler steers shape and color subspaces independently (held-out counter shape 1.00). Alongside, we report two real-domain negatives -- latent metrics can rise while human blind review fails (a 256x256 generation floor), and a data x parameter scaling probe crosses a usability floor while exposing a pi-specific learning-rate instability and a persistent val-loss/perception gap -- and a reusable evaluation protocol. All claims are framed within an honest, small-scale, controlled scope.

## 四、摘要（精简版，约 185 词；若表单限制字数就用这版）
Under compute budgets orders of magnitude smaller than large systems, we hold data, generator, capacity and hyper-parameters fixed and vary only the image representation and its factorization, asking what drives compositional generalization in text-to-image generation. We report a coherent positive result and several honest negatives. Explicitly factorized shape/color decoding, I = S*C + (1-S)*B, reaches near-ceiling held-out accuracy (G2 ~ 0.98-1.0) even with a color-leaky shape branch; factorization, not the encoder input, is the lever. A function-primitive ("pi") tokenizer leads only at 64x64 (G2 0.615), then hits a resolution-fidelity cliff (44.9/27.2/19.3 dB at 64/128/256) and does not transfer (128x128: 0.168). Tiling rescues fidelity but not composition; a GT-supervised decode-side refiner restores reconstruction yet harms generation (0.615 -> 0.420). A global factorized representation (A2-CB) reaches generation G2 ~ 0.99 at 37.5 dB while high-fidelity conv representations fail composition (G2 0.02-0.44): fidelity is not composition. Composition is controllable in factor space (subspace-CFG held-out counter shape 1.00), capacity is not the bottleneck, and 512x512 is VRAM-bound. All claims stay within an honest, small-scale, controlled scope.

## 五、Cover letter（模板）
Dear Editors,

We are submitting the preprint "What Makes an Image Representation Compositional? A Controlled Study with Honest Negatives, a Resolution-to-Factorization Story, and a Real-Domain Floor Probe" for posting on Preprints.org. It is a controlled study of compositional generalization in text-to-image generation: holding data, generator, capacity and hyper-parameters fixed, we isolate the effect of the image representation and its factorization, and report both a load-bearing positive result and several pre-registered honest negatives.

The manuscript is not under consideration for publication elsewhere; the author approves this submission; the work received no external funding; there are no conflicts of interest. Code, experiment scripts and figures are available at https://github.com/ming9247/Pi-compositional-representation.

Sincerely,
Zhutong
School of Materials Science and Engineering, Hunan University of Science and Technology
3299393845@qq.com

## 六、拿到 DOI 之后
把 DOI 发我 → 我把它写进 README 顶部 + `CITATION.cff` → 打 GitHub release（Zenodo 生成代码 DOI）→ 再把代码 DOI 回填论文，实现"论文 ↔ 代码"互相印证。
