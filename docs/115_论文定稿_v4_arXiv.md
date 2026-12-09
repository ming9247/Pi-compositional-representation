# 115 论文定稿 v4（arXiv-ready）

> **中文交付说明（给作者，非正文）**
> - **v4 = v3（docs/112）+ 定稿化**：① 逐项核对 `runs/` 原始 JSON（Appendix D 的 TODO #1）；② 明确区分 **generation G2** 与 **round-trip (rt) G2** 两种口径（v3 在 §4.3/§4.7 混用，已修正）；③ 补 **Fig. 1 架构示意** 与主图；④ 统一措辞（"factorized decoding positive; π non-transferring; decode-side repair = reconstruction artifact"）；⑤ 补作者/致谢/算力/数据许可占位与 **References**；⑥ 附录 D 改为**已完成自检清单**。
> - 正文为**英文投稿口径**（目标 arXiv 预印本，cs.CV）。图表以相对路径引用 `assets/paper/*` 与 `../runs/*`。
> - 数字来源：`runs/griddecode_diag/*.json`、`runs/pi_transfer_diag/*.json`、`runs/shape_source/*`、`runs/pi_adapt/*`、`runs/controlled_bench/*`；逐条列于 Appendix A。
> - 构建 `main.tex` 见发稿包 `docs/arxiv/`（与本文件同源）。

---

# Title

**What Makes an Image Representation Compositional? A Controlled Study with Honest Negatives, a Resolution-to-Factorization Story, and a Real-Domain Floor Probe**

**Authors:** [Author list TBD before upload]　·　**Affiliation:** [TBD]
**Artifacts:** this repository (`docs/`, `runs/`, `scripts/`).　·　**Target:** arXiv preprint (cs.CV).

---

## Abstract

We study what drives *compositional generalization* in text-to-image generation under compute budgets orders of magnitude smaller than large systems, holding data, generator, capacity and hyper-parameters fixed while varying only the image **representation** and its **factorization**. We report a coherent positive picture and several honest negatives. **(i) Factorization, not the encoder input, solves controlled systematicity:** a factorized shape/color decoder (`S·C+(1−S)·B`) reaches near-ceiling held-out accuracy (G2 ≈ 0.98–1.0), even when the shape branch sees raw color channels rather than an oracle mask. **(ii) The function-primitive ("π") advantage is 64²-local and does not transfer:** π leads at 64² (G2 0.615) but a smooth, low-pass function-primitive decoder has a **resolution–fidelity cliff** (recon 44.9/27.2/19.3 dB at 64/128/256²), unfixable by cheap capacity, and π falls to G2 0.168 at 128². **(iii) Tiling is a fidelity repair, not a compositional lever:** tiling 64² tiles with a transformer rescues π (G2 0.607/0.675 at 128/256²), but per-tile tokenizers face a *crop-diversity × fixed-slot* capacity ceiling (~21→27 dB), and tiling breaks a factorized tokenizer. **(iv) Decode-side repair is a reconstruction artifact:** overlapped tiling plus a GT-supervised conv refiner restores reconstruction to 43.5/43.8 dB, yet on *generated* images it **degrades** composition (generation G2 0.615→0.420). **(v) The real lever is a global (non-tiled), explicitly factorized representation:** at 128², high-frequency conv representations break the fidelity cliff (45 dB) but fail composition (G2 0.02/0.44), whereas a factorized A2-CB reaches generation G2 ≈ 0.99 at only 37.5 dB — *fidelity is not composition; factorization is.* **(vi) Capacity is not the bottleneck** (32 slots suffice; more slots add ≤ +0.05 G2) and **512² is blocked by an 8 GB VRAM wall** (256² is our validated ceiling). **(vii) Composition lives in factor space and is controllable:** swapping shape/color factors synthesizes unseen (counter) combinations (shape-acc 0.94 real / 0.97 generated), and a single-pass **subspace-CFG** sampler steers shape and color subspaces independently (held-out counter shape 1.00). Alongside, we report two real-domain negatives — latent metrics can rise while human blind review fails (a 256² generation floor), and a data×parameter scaling probe crosses a usability floor while exposing a π-specific learning-rate instability and a persistent val-loss/perception gap — and a reusable evaluation protocol. All claims are framed within an honest, small-scale, controlled scope.

---

## 1. Introduction

Large T2I systems train on ~10⁷–10⁹ images; whether the image-*representation* matters is hard to isolate there. We take the opposite strategy — a **controlled microscope**: fix data, generator, capacity and training, vary only the representation, and measure *compositional generalization* (rendering attribute combinations never seen together) and its **limits**. Our study evolved through pre-registered experiments in which several attractive hypotheses were falsified by our own controls; the boundary is the contribution.

- **Contribution 1 (controlled positive, reframed).** On a color×shape systematicity task (mo2), **explicitly factorized shape/color decoding** yields near-ceiling held-out accuracy (G2 ≈ 0.98–1.0), driven by the *factorized decoder* — not an oracle mask or a color-blind encoder: swapping the shape-branch input to luminance or raw R,G leaves G2 at 0.945–1.0 (§4.1).
- **Contribution 2 (negative: non-transfer, and its mechanism).** The π tokenizer's 64² superiority (G2 0.615) **does not transfer** (128²: 0.168; 256² tokenizer fails). We explain it *mechanistically*: a smooth function-primitive has a **resolution–fidelity cliff** (44.9→27.2→19.3 dB; §4.2), not fixed by capacity/bands/decoder-width (§4.2′).
- **Contribution 3 (negative: tiling + a decode-side refutation).** Tiling rescues π's fidelity (G2 0.607/0.675) but is a repair, not a lever; per-tile tokenizers are capacity-bound on the crop distribution; and a decode-side "overlap + GT-supervised conv refiner" reaches 43.5/43.8 dB reconstruction yet **harms generation** (generation G2 0.615→0.420) — a reconstruction artifact (§4.2′, §4.2″).
- **Contribution 4 (the real lever).** Across global (non-tiled) representations, **high-frequency conv breaks fidelity but not composition** (45 dB, G2 0.02/0.44), whereas **explicit factorization** reaches generation G2 ≈ 0.99 at 37.5 dB — *fidelity ≠ composition; factorization is the load-bearing lever*, and it round-trips natively to 256² (rt-G2 1.000) (§4.3). Capacity is not the bottleneck (§4.7).
- **Contribution 5 (compositional control).** Because the representation is factorized, **composition happens in factor space and is controllable**: factor transplant synthesizes unseen combinations (shape-acc 0.94 real / 0.97 gen), and a one-pass subspace-CFG sampler steers shape/color independently (counter shape 1.00) (§4.8).
- **Contribution 6 (real-domain negatives + protocol).** On a 256² generation-floor test, latent metrics rise while blind review fails; a data×parameter scaling probe crosses a usability floor but exposes a π lr-instability and a val-loss/perception gap (§5–§6). A reusable protocol (pre-registration, de-dup, memorization control, frozen blind review) is given (§7).

**Scope (explicit):** small-scale controlled/synthetic domains + a real-domain floor probe; models ≤ 327M; single consumer-GPU budgets; **no SOTA claim**.

---

## 2. Related Work

**Compositional T2I & systematicity.** Benchmarks (T2I-CompBench [6]; Concept Discovery) probe attribute binding; systematicity studies [10] show models memorize co-occurrence and fail novel combinations. mo2 is a minimal, fully-controlled instance with ground-truth, calibrated judging.

**Set / function-space & tokenization.** Tokenizer choice (VQ-GAN [2], TiTok [5], latent diffusion [1], patchify) strongly affects generation. A *function-primitive* representation parameterizes each primitive by `(μ,σ,h)`; a *factorized* tokenizer separates shape (occupancy) and color. We test both against patch/VAE baselines under matched budgets, and study their **resolution** and **factor-space** behavior.

**Diffusion / flow backbones.** DiT [3] and PixArt [4] tokenize latents into patches and use adaLN-Zero transformer blocks; we adopt the DiT family as the matched baseline and flow matching [13] as the training objective.

**Evaluation pitfalls.** FID [7]/KID [8]/CLIP [9] and val-loss diverge from human perception; memorization on small data inflates distributional metrics [11,12].

**Controllable / compositional generation.** Classifier-free guidance [14] and composable diffusion combine conditions; we add *subspace* guidance that steers factorized token sub-channels independently.

---

## 3. Method

![Figure 1. The Pi framework. Frozen SD-VAE + CLIP are shared by all arms; the only research variable is the representation. Two representation families are studied: (A) latent patch tokens (real-domain default) and (B) the factorized A2-CB tokenizer (π-native, color-blind occupancy×color, `I = S·C + (1−S)·B`). A Rectified-Flow backbone (π family or DiT/MMDiT baseline) operates on the tokens; decoding is frozen-VAE. Compositional control (factor transplant / subspace-CFG) acts in factor space.](assets/paper/fig_pi_v3_arch.png)

### 3.1 Function-primitive (π) representation and backbone
Each image is a set of *function primitives* `(μ,σ,h)` (position, scale, appearance). The π backbone uses geometry-aware attention, a text operator (FiLM + low-rank `A(c)=UVᵀ`), text cross-attention, and a concept head `g_c`. Real-domain path: frozen SD-VAE + frozen CLIP; 256² → latent 4×32×32 → patch=2 (256×16) → π backbone → frozen VAE decode; only the backbone varies in π-vs-DiT comparisons. The π **decoder** is a smooth Gaussian-attention ("splat") decoder — the source of the resolution cliff (§4.2).

### 3.2 Factorized shape/color tokenizer (A2-CB)
Dual-encoder tokenizer; each of 32 slots carries `[μ₂, σ₂, h_s(8), h_c(8)]` (640-d). Decoding composes `I = S·C + (1−S)·B`, with occupancy `S` from the shape stream `h_s` only and per-slot color `C` from the color stream `h_c` only, over a background `B`. The shape branch is fed (per variant) an oracle mask / luminance / raw channels. This decoder *structurally forces* shape/color separation. Crucially, the token *factor layout* `[μ,σ,h_s | h_c]` is what enables factor-space composition and control (§4.8).

### 3.3 Baselines (controlled)
T-Patch (conv AE 8×8×10), a clean 32-token AE, T-VAE, T-1D, and (for the route-B study) global patch/VAE at native 128². In mo2 all arms share MMDiT-Micro (11.1M), a from-scratch text encoder, a 640-d latent budget, 600 training scenes, identical hyper-parameters (22k steps, batch 64, lr 2e-4, text-drop 0.1, EMA).

### 3.4 Evaluation signals
- **G1 / G2.** Two-(three-)object joint `(hue,shape)` accuracy on **seen** / **held-out (counter)** scenes, by a calibrated SceneJudge (≈1.0 on GT); position-aware HardJudge for variable layouts. We report **generation G2** (a trained generator's outputs) and, where a generator is not run, **round-trip (rt) G2** (encode ground-truth → decode → judge), and we label the two explicitly throughout.
- **Representation probes (no generator).** Encode→decode round-trip judged accuracy ("rt-G2", "counter-shape") quantifies a tokenizer's *representational* ability, decoupled from generation. **Recon PSNR / HF-error** quantify fidelity.
- **R / KID-CLIP / CLIP-score / diversity / human blind review.** As in earlier sections (§5–§7).
- **Seam scan / per-tile PSNR.** Band-vs-interior PSNR around tile boundaries to quantify seams (§4.2′).
- **Factor-composition accuracy.** Judged `(hue,shape)` of a factor-transplanted image vs its intended combination; counter-subset accuracy over held-out pairs (§4.8).

---

## 4. Experiment 1 — Compositional generalization: the load-bearing mechanism

### 4.1 Factorized decoding, not the encoder input, solves mo2 (positive)

Task mo2: two objects, color×shape, only 20 canonical pairs in training; 20 counter-pairs only at test-heldout. Fixed A2-CB + MMDiT, **varying only the shape-branch input** (128², 5 generation seeds):

| Shape-branch input | tokenizer PSNR | round-trip counter-shape | G1 | **generation G2** |
|---|--:|--:|--:|--:|
| oracle mask (color-blind) | 36.9 | 1.000 | 1.000 | **1.000** |
| luminance-norm (no mask) | 36.5 | 0.950 | 1.000 | **1.000** |
| luminance (no mask) | 37.1 | 0.900 | 1.000 | 0.945 |
| raw R,G (color-leaky) | 36.9 | 0.775 | 1.000 | 0.975 |

![Figure 2. Shape-source ablation at 128² (left: generation G2 by shape-branch input; right: tokenizer round-trip counter-shape). Composition is carried by the factorized S·C+(1−S)·B decoder, not by an oracle mask or a color-blind encoder.](../runs/shape_source/fig_shape_source.png)

**Reading.** Composition is carried by the `S·C+(1−S)·B` factorized decoder, **not** a mask or a color-blind encoder. *(Source: `runs/shape_source/summary_shape_source.json`.)*

### 4.2 The function-primitive "advantage" does not transfer (negative)

| Representation (640-d) | 64² G2 | 128² G2 |
|---|--:|--:|
| T-Patch 64×10 | 0.137 | 0.022 |
| T-VAE 8×8×10 | 0.329 | 0.441 |
| **π-T (function primitive)** | **0.615** | **0.168** |
| A2-CB (factorized) | — | **0.985** |

At 128² the ordering reverses; at 256² the π-T tokenizer fails reconstruction (rt_G1≈0.05). The 64² result (π 0.615 vs 0.137/0.049/0.329/0.284, 5 seeds, Holm-significant) is real but **local**.

![Figure 3. mo2 at 64²: π vs four baselines (5 generator seeds). π leads at 64² (G2 0.615 vs 0.137/0.049/0.329/0.284) — a real but local advantage.](assets/paper/fig_mo2_g2.png)

### 4.2′ Mechanism and repair: a resolution–fidelity cliff

**Diagnosis.** Encoding/decoding mo2 (no generator): π-T is near-lossless at 64² (PSNR **44.9 dB**) but collapses (128²: **27.2 dB**; 256²: **19.3 dB**), HF-error **0.01→0.16→0.49**; conv patch/VAE stay ~45 dB; A2-CB reaches 36.9 dB at 128². Capacity does **not** fix it (128²: 2× slots 22.3 dB, more Fourier bands 23.3, A1 strong-decoder 20.7 — all ≤ 27.2). The limit is the **smooth, low-pass Gaussian-attention decoding**.

![Figure 4. The π resolution–fidelity cliff: π-T reconstruction degrades from 44.9 dB (64²) to 19.3 dB (256²) while conv baselines stay ~45 dB.](../runs/pi_transfer_diag/fig_pi_transfer.png)

**Repair — tiling.** Tile into 64² tiles, per-tile-retrained tokenizer, transformer across tiles:

| method | 128² G2 | 256² G2 |
|---|--:|--:|
| π-T single-shot | 0.168 | tokenizer fails |
| **Tiled-π + Transformer** | **0.607** | **0.675** |

**Per-tile capacity diagnosis.** The per-tile tokenizer, trained on random 64² crops, reconstructs only **~21 dB** (vs its full-scene sibling at 42.6 dB — *same architecture, same steps, data differs*). Data-driven crop classification shows **"clipped-object" is a pseudo-culprit**: whole-object crops 20.4 dB ≈ cut crops 20.3 dB, and even the 42.6-dB full-scene tokenizer drops to 15 dB on crops. Retraining the crop tokenizer 6k→20k steps lifts 20.7→26.9 dB (K32 saturates) — i.e., ~6 dB is under-training and the rest is a **crop-diversity × fixed-slot capacity ceiling (~27 dB)**. So tiling's residual loss is *per-tile representation capacity*, not seams per se (seam contrast ~5–12 dB depending on resolution).

### 4.2″ Decode-side repair is a reconstruction artifact

**Reconstruction side (looks perfect).** Overlapped tiling (cross-tile redundancy) + a cross-cell, GT-supervised conv refiner restores reconstruction to **43.5 dB (128²) / 43.8 dB (256²)**, pressing seam contrast 12.5→2.2 dB at 256².

| 128² arm | PSNR | HF-err | seam contrast |
|---|--:|--:|--:|
| baseline (non-overlap) | 30.61 | 0.21 | 5.20 |
| overlap_s16 | 32.28 | 0.14 | 6.99 |
| baseline + refiner | 33.77 | 0.11 | 7.32 |
| **overlap_s16 + refiner** | **43.47** | 0.02 | 4.29 |

![Figure 5. Decode-side reconstruction vs generation. Overlap+refiner restores 128² reconstruction to 43.5 dB, but the same repair applied to a generator's output lowers generation G2 from 0.615 to 0.420.](../runs/griddecode_diag/refiner_compare_128.png)

**Generation side (refuted).** Attaching the same decoder-side repair to a *generator's* output — training the refiner on (generated → GT) pairs and judging G1/G2 — **hurts** composition:

| metric | raw generation | + decoder refiner |
|---|--:|--:|
| G1 (seen) | 1.000 | 1.000 |
| **generation G2 (held-out)** | **0.615** | **0.420 ↓** |
| G2 shape acc | 0.607 | 0.420 ↓ |

**Why.** (a) Generation has only disjoint tiles — **no overlap redundancy** to fuse; (b) a GT-supervised refiner learns the *training-combination shape prior* and, on held-out counter combos, **erases the correct shape** (G1 flat, G2 down = classic supervised post-processing bias). **Verdict: decode-side "overlap + refiner" is a reconstruction artifact; it does not transfer to generation and harms composition.** *(Source: `runs/griddecode_diag/{refiner_128,refiner_256,gen_refine_128}.json`.)*

### 4.3 The real lever: a global (non-tiled), explicitly factorized representation

Drop tiling; compare **global** representations at 128² (same generator/22k steps/5 seeds; recon computed on mo2-128 val):

| Representation (global, 128²) | type | recon PSNR | HF-err | G1 | **generation G2** |
|---|---|--:|--:|--:|--:|
| pi_t (smooth π, 32 slots) | function primitive | 27.05 | 0.160 | 0.933 | **0.168** |
| patch (conv AE 8×8) | global high-freq | 45.36 | 0.011 | 1.000 | **0.022** |
| tvae (conv VAE 8×8) | global high-freq | 45.63 | 0.011 | 1.000 | **0.441** |
| **A2-CB (factorized)** | global factorized | 37.53 | 0.020 | 1.000 | **0.985** |

![Figure 6. Fidelity is not composition. Recon PSNR (x) vs generation G2 (y) at 128². The 45-dB conv representations sit at G2 ≈ 0.02–0.44, while the lower-fidelity (37.5-dB) factorized A2-CB sits near G2 ≈ 0.99.](../runs/griddecode_diag/routeB_fidelity_vs_G2.png)

**Two hard facts.** (1) *Breaking the fidelity cliff needs only high-frequency/conv* (patch/tvae 45 dB) — a global function + high-freq decoder is fully viable **for fidelity**. (2) *But fidelity ≠ composition*: 45-dB patch has G2 **0.022**; the lower-fidelity (37.5-dB) **factorized** A2-CB has generation G2 **0.985**. → **The compositional lever is the factor structure in the representation — not pixel fidelity, not tiling, not decode-side post-processing.**

**Native scaling.** A2-CB scales natively without tiling: **generation G2 0.985 (128², 5 seeds; per-seed 1.00/0.975/0.975/0.975/1.00)** and, as a tokenizer probe, **round-trip G2 1.000 at 256²** with recon 35.8→35.7 dB (§4.7). *(Note: a full 256² generation run was not trained; the 256² figure is a round-trip probe, deliberately labelled as such.)* *(Source: `runs/pi_adapt/evals/piG0_s*`, `runs/griddecode_diag/{routeB_recon_128,a2cb_scaling}.json`.)*

### 4.4 Is color-blindness a lever? Multi-seed controls (corrective negative)
Representation-level counter-shape fidelity on a harder variable-layout + distractor benchmark (mo2h), 3 tokenizer seeds × {32,48} slots:

| Capacity | Input | counter-shape mean [min,max] | rt_G2 mean [min,max] |
|---|---|---|---|
| 32 | mask | **0.900 [.875,.925]** | 0.850 [.825,.875] |
| 32 | lumnorm | **0.825 [.800,.850]** | 0.800 [.775,.825] |
| 48 | mask | 0.775 [.625,.900] | 0.683 [.575,.800] |
| 48 | lumnorm | 0.817 [.800,.825] | 0.708 [.675,.750] |

An initial single-seed "≈2×" collapses to **≈+0.07 at 32 slots and vanishes at 48 slots**. Color-blindness is a small, capacity-dependent term, not a lever.

### 4.5 A second (3-object) task also saturates
On a true three-object color×shape task (c2, 64²), A2-CB + MMDiT saturates (mask/lumnorm/leaky G2 = 0.978/0.900/1.000; G1 1.0); non-monotone ordering indicates ceiling + single-seed noise.

### 4.6 Can we build a *discriminative* synthetic benchmark? (boundary)
Making mo2 genuinely harder (variable positions/sizes + background distractors; position-aware HardJudge calibrated 1.0): G2 collapses to 0.16–0.29 — *but the generator fails the seen task* (G1≈0.135, 0.210 even at 48 slots/2400 imgs/30k steps). The synthetic family is a *difficulty cliff*: easy→saturated, hard→below the generation floor. Representation probes are fine in the hard regime (mask-48 rt_G2=0.80), so the bottleneck is generation capacity/data, not representation.

### 4.7 Boundary: capacity is not the bottleneck; 512² hits a VRAM wall

**Capacity sweep (A2-CB, 128², n_slots ∈ {32,48,64}, 6000 steps; G2 columns are round-trip probes):**

| n_slots | recon PSNR | rt G1 | rt G2 | cnt_shape |
|---|--:|--:|--:|--:|
| 32 | 36.99 | 1.000 | 0.875 | 0.900 |
| 48 | 38.56 | 1.000 | 0.900 | 0.900 |
| 64 | 38.44 | 1.000 | 0.925 | 0.950 |

Recon saturates by 48 slots; rt-G2 rises only +0.05 for 2× slots. **Capacity is not the compositional bottleneck; 32 slots suffice; the lever is factorization, not slot count.** *(Source: `runs/griddecode_diag/a2cb_slot_sweep_128.json`.)*

**512².** A2-CB scales cleanly 128→256 (recon 35.8/35.7 dB; rt-G2 0.925→1.000). At 512² on an 8 GB GPU, batch is forced to 4 → ~6–7× fewer samples → under-trained (EMA val **18.2 dB**, still descending) and `compute_stats` OOM loses the ckpt; the run conflates under-training with possible capacity. **256² is our validated ceiling; 512² needs ≥16 GB or gradient accumulation (multi-hour) and is left as future work.** *(Normalization note: the synthetic object pixel size is fixed, so 512² mostly enlarges the background — a canvas-scaling, not object-detail, probe.)*

### 4.8 Composition lives in factor space and is controllable

A2-CB token `[μ,σ,h_s | h_c]`: **shape factor** `[μ,σ,h_s]`, **color factor** `[h_c]`. **Factor transplant** (no training) — splice shape factor of reference A with color factor of reference B (`I = S(μ,σ,h_s)·C(h_c)`):

| composition | both | hue | shape | (held-out counter) shape |
|---|--:|--:|--:|--:|
| real-image encode | 0.875 | 0.963 | 0.963 | **0.944** |
| **generator-sampled tokens** | 0.925 | 1.000 | 0.963 | **0.971** |

**Online factor control (subspace-CFG, one pass).** At each flow step, guide the *shape subspace* `0:12` with a shape-reference prompt and the *color subspace* `12:20` with a color-reference prompt:

| sampler | both | hue | shape | (held-out counter) shape |
|---|--:|--:|--:|--:|
| plain full prompt | 1.000 | 1.000 | 1.000 | 1.000 |
| **subspace-CFG (online)** | 0.958 | 0.979 | **0.992** | **1.000** |

![Figure 7. Factor-space control. Left: two-pass factor transplant (shape of A + color of B) synthesizes held-out counter combinations. Right: single-pass subspace-CFG steers shape and color sub-channels independently.](../runs/griddecode_diag/factor_guidance_128.png)

**Reading.** (i) From two *in-distribution* samples, factor transplant synthesizes *held-out* counter combinations (shape 0.94 real / 0.97 generated). (ii) A single-pass **subspace-CFG** lets the sampler steer shape and color independently (counter shape 1.00), matching—slightly below—plain prompting. **Honest caveat:** A2-CB's *plain* prompt already reaches G2≈1.0, so subspace-CFG does not raise G2; its value is a **controllable interface** (condition split across two references; single-axis editing) that follows directly from the factorized representation. (Subspace-CFG is marginally below plain because attention still couples the sub-channels.) *(Source: `runs/griddecode_diag/{factor_compose_128,factor_compose_gen_128,factor_guidance_128}.json`.)*

**Summary of §4.** In controlled synthetic systematicity, composition is governed by **whether the representation explicitly factorizes** — not by color-blindness, the π structure, tiling, decode-side repair, or slot count. Fidelity can be bought with high-frequency convs (45 dB) but that yields G2≈0; factorization buys composition (G2≈0.99) at lower fidelity. And because it is factorized, composition is *controllable in factor space*.

---

## 5. Experiment 2 — Real-domain generation floor (negative)

Setup: qwen15k, 12k/1.5k/1.5k prompt-disjoint; 256²; DiT, patch=2 (256×16), w768/d16, 50k steps, b32.

| Metric | Result | Gate |
|---|---:|---|
| R (CFG 1.0) | **0.6582** (95% CI [0.609,0.707]); baseline 0.148 (4.4×) | pass (≥0.30) |
| seed guard | 0.9076 | pass (≥0.90) |
| human blind (64 imgs) | 17.19% / 92.19% / 89.06% / 1.56% | any <50% ⇒ **FAIL** |

Verdict: **STEP1-FAIL** — R and val-flow rise without visual usability.

![Figure 8. Step-1 real-domain generation floor: latent metrics pass but human blind review fails.](assets/paper/fig_step1_blind.png)

---

## 6. Experiment 3 — Scale-1 scaling probe

Setup: qwen30k (30k/24k/3k/3k prompt-disjoint); π_v2a 327.1M (lr 5e-5) vs DiT 314.5M (lr 1e-4); 80k steps, b32, patch2 (256×16), EMA.

| Metric | π 327M | DiT 314M |
|---|---:|---:|
| val-flow best | **0.908@80k** | 0.923@62k |
| R | 1.115 | 1.281 |
| KID-CLIP ↓ | 0.309 | **0.202** |
| CLIP-score ↑ | 0.215 | **0.232** |
| diversity ↑ | 0.136 | **0.162** |
| blind (pooled) | 37.5% (30/80) | **53.8% (43/80)** |

Both cross a qualitative usability floor; **DiT marginally usable, π not** (≥π on all 5 raters, sign p=0.0625); gap concentrates on **portraits**. **π lr-instability:** at lr 1e-4 π-327M diverges after 28k; lr 5e-5 fixes it. **π↔DiT functional alignment:** paired latent cosine 0.794 (token-mean 0.961), pixel 0.916; portraits the divergence hotspot (0.708 vs 0.813); π's face failure is *misregistration/ghosting*, not blur.

![Figure 9. Scale-1: a data×parameter scaling probe crosses a usability floor (DiT marginally usable, π not) and exposes a π-specific lr instability.](assets/paper/fig_scale1_blind_verdict.png)

---

## 7. Evaluation Protocol (methodology contribution)

Pre-registration + unique archival matrix; de-duplication with true hold-out (37% dups / 65% val leak on the older set; five 90M models all lose to a ~2k-param Gaussian baseline on 81 true hold-out images); memorization control (nearest-training-image latent RMS 0.05 vs 1.25 real-new reference); frozen blind review with Wilson CIs and low-base-rate audits; **representation probes decoupled from generation** (round-trip / occupancy IoU / counter-shape fidelity vs generated metrics — as in §4).

---

## 8. Discussion

- **What is load-bearing is *factorization*, not input, not fidelity, not tiling, not post-processing.** A decoder that forces shape/color separation makes binding easy; high-frequency conv can match pixel fidelity yet fail composition (G2 0.02 at 45 dB); a GT-supervised decode-side refiner restores reconstruction but harms generation.
- **Composition is a property of the representation, and it is controllable.** Because `S·C+(1−S)·B` factors the token `[μ,σ,h_s|h_c]`, one can transplant factors and steer sub-channels at sampling time to synthesize unseen combinations — a capability absent from monolithic/high-freq representations.
- **Why the π backbone is not the win.** Across 6-arm 80k, P3 (π generator vs T-VAE), M3, and Step-1/Scale-1, the π *backbone* never clears a pre-registered advantage threshold; what survives from the π line is the **factorized color-blind tokenizer** and text cross-attention. We report this as a deliberate negative.
- **Why true composition depth is hard.** The synthetic family is saturated for a good factorized tokenizer and steep (below generation floor) when harder; a discriminative compositional benchmark with a passing generation floor is open.
- **Why real-domain lags.** At 256² / 12k–30k images, both backbones are far below the data regime; faces hardest — data/resolution limits, not evidence of an intrinsic π face defect within one seed.
- **Metrics decouple.** R/val-flow/KID/CLIP trade off against perception; human evaluation must arbitrate.

---

## 9. Limitations

1. **Data** ~3 orders smaller than large T2I; over-fits after ~62k steps.
2. **Resolution** 256² validated; **512² blocked by 8 GB VRAM** (batch4 under-trained 18 dB, ckpt OOM) — needs ≥16 GB / grad-accum.
3. **Composition experiments (§4)** synthetic, single-task-family, mostly single training seed (except the mo2 5-seed headline and the §4.4 3-seed probe); reconstruction numbers depend on the simple distribution (2 objects, fixed bg, fixed object pixel size).
4. **Decode-side refiner (§4.2″)** is GT-supervised and only valid for reconstruction; it harms generation — a negative result we report deliberately.
5. **Factor composition / subspace-CFG (§4.8)** validated on real-image and generated tokens in the controlled task; **plain prompting already G2≈1.0**, so subspace-CFG's value is controllability, not G2; sub-channel coupling causes minor artifacts.
6. **Scale-1** single seed / 16 captions → directional; blind review fragile (one lenient rater).
7. **No architectural superiority claim (π backbone)**; controlled/synthetic scope; several corrective negatives about our own hypotheses.
8. **Mechanism/repair arms** single training seed; tiling assumes objects do not straddle tile boundaries (overlap helps but does not fully close seams); A2-CB@256² reuses a pre-existing tokenizer, and the 256² figure is a round-trip probe (no 256² generation run).

---

## 10. Conclusion

Under a controlled microscope, **explicit shape/color factorization in the representation** — not a color-blind encoder, an oracle mask, a high-fidelity conv decoder, tiling, or decode-side repair — is the single load-bearing and *scalable* lever for composition: it yields near-ceiling held-out accuracy (generation G2≈0.985 at 128²; round-trip G2 1.000 at 256²) at modest fidelity, whereas a smooth function-primitive is 64²-local (resolution cliff 44.9→19.3 dB) and can be rescued at higher resolution only by tiling (a fidelity repair, G2 0.61–0.68) whose decode-side "improvements" are reconstruction artifacts that harm generation (G2 0.615→0.420). Capacity is not the bottleneck, 512² is VRAM-bound, and — because the representation is factorized — composition lives in factor space and is controllable (transplant/online subspace-CFG synthesize unseen combinations, counter shape 0.94–1.00). On the real domain, latent metrics can rise while perception fails, and a scaling probe crosses a usability floor while exposing a π lr-instability and a val-loss/perception gap. We release a rigorous small-scale protocol and frame all claims — including the negatives — within an honest, controlled scope.

---

## Acknowledgments

We thank the anonymous raters of the frozen blind reviews. [Funding / institutional acknowledgments TBD.]

## Compute & Data Statement

All experiments ran on consumer GPUs (a laptop RTX 4060 8 GB for the controlled/synthetic study and speed baselines; RTX 4090 / 5090 cloud instances for the real-domain Step-1, M3 and Scale-1 runs). Total cloud spend for the reported cloud runs was on the order of a few tens of USD. The synthetic mo2 family is programmatically generated (no license). The real-domain study uses a public self-generated dataset (Qwen-Image-Self-Generated-Dataset, `diffusion_db` subset); frozen SD-VAE (ft-mse) and CLIP ViT-L/14 are used under their respective model licenses. No proprietary or personal data is used.

## Reproducibility

Pre-registration records and deviations are logged per experiment (§7, Appendix B). Key configs, seeds and run directories are listed in Appendix A/C. The controlled-study code paths are `scripts/{diag_routeB_recon,sweep_a2cb_slots,exp_factor_compose,exp_factor_compose_gen,exp_factor_guidance,diag_a2cb_scaling,diag_probe,diag_crop_types,exp_refiner,eval_tiled_refine}.py`.

---

## References

1. Rombach et al. High-Resolution Image Synthesis with Latent Diffusion Models. CVPR 2022.
2. Esser et al. Taming Transformers for High-Resolution Image Synthesis (VQ-GAN). CVPR 2021.
3. Peebles & Xie. Scalable Diffusion Models with Transformers (DiT). ICCV 2023.
4. Chen et al. PixArt-α. ICLR 2024.
5. Yu et al. An Image is Worth 32 Tokens for Reconstruction and Generation (TiTok). NeurIPS 2024.
6. Huang et al. T2I-CompBench. NeurIPS Datasets & Benchmarks 2023.
7. Heusel et al. GANs Trained by a Two Time-Scale Update Rule (FID). NeurIPS 2017.
8. Bińkowski et al. Demystifying MMD GANs (KID). ICLR 2018.
9. Radford et al. Learning Transferable Visual Models From Natural Language Supervision (CLIP). ICML 2021.
10. Lake & Baroni. Generalization without Systematicity. ICML 2018.
11. Somepalli et al. Diffusion Art or Digital Forgery? CVPR 2023.
12. Carlini et al. Extracting Training Data from Diffusion Models. USENIX Security 2023.
13. Lipman et al. Flow Matching for Generative Modeling. ICLR 2023.
14. Ho & Salimans. Classifier-Free Diffusion Guidance. NeurIPS Workshop 2021.

---

## Appendix A — Key numbers (provenance in `runs/`)

- **mo2 64²:** π G2 **0.615** vs 0.137/0.049/0.329/0.284 (5 seeds, Holm) — `runs/p3/final_stats.json`, docs/27/28.
- **128² representations:** π-T 0.168, patch 0.022, T-VAE 0.441, A2-CB **0.985 (generation, 5 seeds)** — `runs/controlled_bench/`, `runs/pi_adapt/evals/piG0_s*`, docs/63/70/72.
- **shape-source (mo2 128²):** mask 1.000 / lumnorm 1.000 / lum 0.945 / leaky 0.975 — `runs/shape_source/summary_shape_source.json`, docs/93.
- **c2 3-obj:** mask 0.978 / lumnorm 0.900 / leaky 1.000 — `runs/ec_c2/*`, docs/94.
- **mo2h hard:** mask G2 0.293/G1 0.135; lumnorm 0.158; 48-slot/2400 mask G1 0.210/G2 0.173 — `runs/ec_hard*`, docs/95.
- **repr multi-seed:** 32 mask 0.900[.875,.925]/lumnorm 0.825; 48 mask 0.775/lumnorm 0.817 — `runs/ec_hardcal_seed/*`, docs/96.
- **π fidelity cliff:** PSNR 44.9/27.2/19.3 dB & HF 0.01/0.16/0.49 at 64/128/256²; capacity probes (K=64 22.3, b16 23.3, A1 20.7) — `runs/pi_transfer_diag/{diag_existing,diag_capacity}.json`, docs/99.
- **Tiled-π + Transformer:** 128² G2 0.607, 256² G2 0.675 — docs/100/104, `runs/pi_transfer_diag/tiled_*`.
- **Per-tile crop tokenizer:** 21.75 dB (crop) vs 42.58 dB (full-scene); whole 20.42 ≈ cut 20.26; 6k→20k 20.67→26.95 dB — `runs/pi_transfer_diag/cropTok64{,_long}`, docs/105.
- **Decode-side recon:** overlap_s16+refiner **43.47 dB @128 / 43.78 dB @256**, seam contrast 12.5→2.2 @256; generation refiner G2 **0.615→0.420** — `runs/griddecode_diag/{refiner_128,refiner_256,gen_refine_128}.json`, docs/105.
- **Global representations 128²:** pi_t 27.05/0.168, patch 45.36/0.022, tvae 45.63/0.441, A2-CB 37.53/0.985 — `runs/griddecode_diag/{routeB_recon_128,routeB_fidelity_vs_G2}`, docs/106.
- **Capacity sweep 128² n_slots 32/48/64:** recon 36.99/38.56/38.44, rt-G2 0.875/0.900/0.925 — `runs/griddecode_diag/a2cb_slot_sweep_128.json`, docs/108.
- **512²:** A2-CB 18.2 dB (batch4, under-trained, ckpt OOM); 128/256 = 35.8/35.7 dB, rt-G2 0.925→1.000 — `runs/griddecode_diag/a2cb_scaling.json`, docs/107.
- **Factor composition:** real 0.875/0.963/0.963 (counter 0.944); gen 0.925/1.000/0.963 (counter 0.971); subspace-CFG 0.958/0.979/0.992 (counter 1.000) — `runs/griddecode_diag/{factor_compose_128,factor_compose_gen_128,factor_guidance_128}.json`, docs/109/111.
- **Step-1:** R 0.6582 (CI .609–.707) vs 0.148; blind 17.19/92.19/89.06/1.56 → STEP1-FAIL — `runs/genfloor/dit_p2_s0/step1_verdict.json`, docs/56.

## Appendix B — Pre-registration deviations (Scale-1)
D1 `part_ab` continuation; D2 `build_qwen30k` channel-std bug; D3 CLIP xet stall; D4 data build ~3 h; **D5 π lr 1e-4→5e-5 rerun**; **D6 KID-vs-step missing**. Log: `runs/scale/cloud/deviation_log.md`.

## Appendix C — Artifacts & reproducibility
Composition/mechanism: `scripts/{diag_probe,diag_crop_types,exp_griddecode,exp_refiner,eval_tiled_refine,diag_routeB_recon,plot_routeB,train_tokenizer_factorized,sweep_a2cb_slots,diag_a2cb_scaling,exp_factor_compose,exp_factor_compose_gen,exp_factor_guidance}.py`. Figures: `assets/paper/*.png`, `runs/griddecode_diag/*.png`, `runs/pi_transfer_diag/*.png`. Chinese full narrative: `docs/105–111`; cumulative storyline: `docs/110`; architecture master spec: `docs/114`.

## Appendix D — Pre-submission checklist (self-audited)
- [x] **Numbers cross-checked** against `runs/` JSON (Appendix A); all headline values verified 2026-12-09.
- [x] **G2 metric labelled**: generation G2 vs round-trip (rt) G2 distinguished in §3.4, §4.3, §4.7.
- [x] **Figure 1 (architecture schematic)** added (`assets/paper/fig_pi_v3_arch.png`); main "fidelity vs composition" figure (`routeB_fidelity_vs_G2.png`) present.
- [x] **Figure paths** corrected to `assets/paper/*` and `../runs/*`.
- [x] **Wording unified**: "factorized decoding positive; π non-transferring; decode-side repair = reconstruction artifact".
- [x] **Authors / acknowledgments / compute / data-license** placeholders in place (fill before upload).
- [ ] **512² (≥16 GB / grad-accum)** and **full-generation slot sweep** left as stated future work (not blocking the preprint).
- [ ] **Final author metadata + arXiv category + license** to be set at upload (see `docs/arxiv/README_SUBMISSION.md`).
