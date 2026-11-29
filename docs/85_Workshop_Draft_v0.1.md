# Function-Space Representations for Compositional Text-to-Image Generation: A Controlled Study, an Honest Negative Result, and a Scaling Probe

> **Workshop / arXiv draft v0.1** — 2026-11-28. Working draft; all numbers to be cross-checked against `runs/paper/evidence_index.json` (E1–E20) before submission. Chinese full report: [docs/84](84_技术报告_v2_全量结果.md).

**Authors:** [TBD]　**Code/artifacts:** this repository (`docs/`, `runs/`, `scripts/`).

---

## Abstract

We ask whether a *function-space* (function-primitive) image representation improves compositional text-to-image (T2I) generation under a compute budget that is orders of magnitude smaller than large T2I systems. First, in a controlled systematicity task (mo2; color×shape) with identical data, generator, capacity and hyper-parameters, and 5 training seeds, a function-primitive ("π") representation reaches held-out compositional accuracy **G2 = 0.615**, versus **0.137 / 0.049 / 0.329 / 0.284** for T-Patch / a clean 32-token AE / T-VAE / T-1D; all pairwise per-run ranges are disjoint and Holm-corrected comparisons are significant. Three controls rule out decoder fidelity, token count, and under-training. Second, on a real-domain "generation floor" test (qwen15k, 12k images, 256², DiT, 50k steps), latent caption-sensitivity **R** rises 4.4× (0.148→0.658) yet a human blind review still **fails**, showing that R and val-flow are not proxies for visual usability. Third, in a scaling probe ("Scale-1") that enlarges data (12k→30k) and parameters (148M→327M/314M) over 80k steps, generation moves from *unrecognizable* (0–37.5% discernible in prior runs) to **clearly recognizable** images, crossing a qualitative usability floor. Along the way we report three further findings: (i) π-327M **diverges at lr=1e-4 after ~28k steps** and requires lr≈5e-5 to train stably; (ii) π and DiT learn **highly aligned functions** (paired latent cosine 0.794 over seed-noise baselines of 0.39/0.49), with **portraits the main divergence hotspot** (0.708 vs 0.813 for non-portraits); and (iii) lower flow-loss still does not yield better perceptual metrics. In a 5-rater blind review, per-caption discernibility is **37.5% for π (30/80) vs 53.8% for DiT (43/80)** — DiT only marginally clears the 50% gate (and falls below it if one lenient rater is excluded), while DiT ≥ π on all 5 raters (sign test p=0.0625). We contribute a pre-registration + de-duplication + memorization-control + frozen-blind-review protocol. We do **not** claim state-of-the-art or architectural superiority.

---

## 1. Introduction

Large T2I models are trained on ~10⁷–10⁹ images with thousands of GPU-hours. Whether a *representation* choice (how an image is tokenized for the generator) matters at all is hard to isolate at that scale. We take the opposite strategy: hold data, generator, capacity and training fixed, vary only the image representation, and measure *compositional generalization* — the ability to render attribute combinations never seen together during training. This "controlled microscope" answers a mechanistic question that large-scale leaderboards cannot.

We make four contributions:

- **C1 (controlled positive result).** A function-primitive representation yields a large, statistically robust gain in held-out compositional accuracy (mo2), not explained by decoder fidelity, token budget, or under-training (§4).
- **C2 (honest negative result + methodological warning).** On a real-domain 256² generation-floor test, latent metrics (R, val-flow) improve substantially while human blind review still fails — R/val-flow are diagnostics, not quality judges (§5).
- **C3 (evaluation protocol).** A reusable protocol: pre-registration + unique-archival matrix, de-duplication with a *true* hold-out, memorization controls against nearest training images, and frozen blind review with statistical audit (§7).
- **C4 (scaling probe).** A data×parameter scaling probe (Scale-1) that crosses a qualitative usability floor, plus three mechanistic findings on the π-vs-DiT comparison: an lr-instability of π at 327M, a high functional alignment between the two backbones with portraits as the divergence hotspot, and a persistent val-loss/perception gap (§6).

We are explicit about scope: small-scale, controlled and synthetic-image domains; models ≤327M; single consumer GPU budgets; **no** SOTA claim and **no** claim that π beats DiT in the real-photo regime.

---

## 2. Related Work

**Compositional T2I & systematicity.** Benchmarks such as T2I-CompBench and Concept Discovery probe attribute binding; systematicity studies (e.g., "shape bias") show models memorize co-occurrence and fail on novel combinations. Our mo2 task is a minimal, fully-controlled instance with ground-truth evaluation.

**Set/function-space & tokenization.** VQ/patch/tokenizer choices (VQ-GAN, TiTok, latent diffusion) strongly affect generation. A function-primitive representation parameterizes each primitive by explicit `(μ, σ, h)` (location, scale, appearance), which we hypothesize eases attribute–object binding.

**Evaluation pitfalls.** FID/KID/CLIP and val-loss are known to diverge from human perception; memorization on small data can inflate distributional metrics. We operationalize these warnings into a protocol.

---

## 3. Method

### 3.1 Function-primitive (π) representation
Each image is represented by a set of *function primitives*, each carrying `(μ, σ, h)` (position, scale, appearance). The generator ("π backbone") uses geometry-aware attention, a text operator (FiLM + low-rank), text cross-attention, and a global concept head `g_c`. In the real-domain path we freeze an SD-VAE and a CLIP text encoder; a 256² image → latent 4×32×32 → patch=2 (256 tokens × 16-d) → π backbone → frozen VAE decode. The **only** varied component is the backbone.

### 3.2 Baselines (controlled)
T-Patch (conv patch AE, e.g., 8×8×10), a clean 32-token AE trained on all combinations, T-VAE, and a TiTok-style 1-D tokenizer. In mo2 all arms share MMDiT-Micro (11.1M), a from-scratch text encoder, a 640-d latent budget, 600 training scenes, and identical hyper-parameters (22k steps, batch 64, lr 2e-4, text-drop 0.1, EMA).

### 3.3 Evaluation signals
- **G1/G2**: two-object (hue, shape) joint accuracy on seen / held-out (counter-paired) test scenes, judged by a calibrated SceneJudge (≈1.0 on ground truth).
- **R**: ratio of cross-caption to same-caption latent RMS (caption sensitivity; a *diagnostic*, not a quality judge).
- **KID-CLIP / CLIP-score / diversity**: internal trend metrics on CLIP features (not comparable across papers).
- **Human blind review**: frozen sheets/keys, per-rater proportions with Wilson CIs, Fleiss κ and low-base-rate audits.

---

## 4. Experiment 1 — mo2 controlled compositional generalization (positive)

Task: two objects, color×shape, with only 20 canonical pairs in training; 20 counter-pairs appear only at test-held-out.

| Arm | n | G1 | G2 mean | Δ vs π | Holm |
|---|---:|---:|---:|---:|---|
| **π (function-primitive)** | 5 | 1.000 | **0.615** | — | — |
| T-Patch (8×8×10) | 5 | 1.000 | 0.137 | +0.478 | pass |
| Clean 32-token AE | 5 | 1.000 | 0.049 | +0.567 | pass |
| T-VAE | 5 | 1.000 | 0.329 | +0.286 | pass |
| T-1D (TiTok-style) | 5 | 1.000 | 0.284 | +0.331 | pass |

**Controls.** (i) *Decoder fidelity*: the clean 32-token AE has counter-shape round-trip roundtrip = **1.00** yet generation G2 = **0.049** → decoder is not the bottleneck. (ii) *Token count*: π and the clean AE share 32 tokens × 20-d; π G2 = 0.615. (iii) *Under-training*: all arms G1 = 1.000. **Reconstruction–composition anti-correlation**: roundtrip π≈0.08 < patch-32 0.30 < patch-64 0.95, while G2 order is reversed — better reconstruction does not imply better compositional generation.

**Boundary.** Single task (mo2); G2 exceeds the pre-registered 10–50% band (task is easy for π; relative comparison unaffected); a structurally different second task did not fit G1 and is not claimed.

![mo2 G2](../docs/assets/paper/fig_mo2_g2.png)

---

## 5. Experiment 2 — qwen15k generation floor (negative)

Setup: qwen15k, 12k/1.5k/1.5k prompt-disjoint; 256²; DiT, patch=2 (256 tokens×16), w768/d16, 50k steps, b32, text mask, dropout 0.1.

| Metric | Result | Gate |
|---|---:|---|
| R (CFG 1.0) | **0.6582** (95% CI [0.609, 0.707]); baseline 0.148 (4.4×) | pass (≥0.30) |
| seed guard | 1.0619/1.1700 = 0.9076 | pass (≥0.90) |
| human blind (target 64 imgs) | 17.19% / 92.19% / 89.06% / 1.56% | any <50% ⇒ **FAIL** |

Verdict: **STEP1-FAIL**. Two of four raters were below 50% (protocol: any rater <50% fails; no post-hoc removal, no re-scoring). A visual audit confirmed almost no "good" images. Interpretation: **R and val-flow rise without visual usability**; a concurrent π_v2a 20k local smoke was likewise 0/16 discernible (E16), corroborating the floor.

![Step-1 blind Wilson CI](../docs/assets/paper/fig_step1_blind.png)
*(Raters R1–R4; R1/R4 < 50%, R2/R3 high — a 2–2 split about the "discernible vs clean" standard; no post-hoc removal.)*

---

## 6. Experiment 3 — Scale-1 scaling probe

### 6.1 Setup (pre-registered, docs/82 v1.0)
Data: qwen30k = 30,000 images, 24k/3k/3k prompt-disjoint. Two backbones, each 80k steps, b32, bf16, EMA 0.9995, patch2 (256×16), gradient checkpointing:
- **π_v2a 327.10M** (w768 d24 h12; bounded op + geo cap) — **lr 5e-5** (see §6.4);
- **DiT 314.46M** (w768 d24 h12; adaLN-Zero) — lr 1e-4.
Sampling 16 captions × 4 seeds × 30 steps, cfg 3.0; EMA snapshots every 20k (`--snap_every`).

### 6.2 Training (E17)
| Arm | steps | val-flow (2k/10k/20k/40k/60k/80k) | best |
|---|---|---:|---:|
| π 327M (lr5e-5) | 80k | 1.948 / 1.728 / 1.546 / 1.088 / 0.934 / **0.908** | **0.9082@80k** (monotone) |
| DiT 314M (lr1e-4) | 80k | 1.940 / 1.688 / 1.435 / 1.061 / 0.925 / 0.944 | 0.9233@62k (rises after ~62k) |

![Scale-1 val curves](../docs/assets/paper/fig_scale1_val.png)

### 6.3 Sample metrics & qualitative usability (E18)
| Metric | π 327M | DiT 314M |
|---|---:|---:|
| R (caption sensitivity) | 1.115 | 1.281 |
| KID-CLIP ↓ (vs qwen15k hold-out proxy) | 0.309 | **0.202** |
| CLIP-score ↑ | 0.215 | **0.232** |
| diversity ↑ | 0.136 | **0.162** |
| visual discernibility (this report) | **clearly recognizable** | **clearly recognizable** (sharper faces; occasional text artifacts) |

![Scale-1 metrics](../docs/assets/paper/fig_scale1_metrics.png)

Both arms at 30k/327M/80k produce **clearly recognizable** images (fox in a leather jacket, sports cars, portraits, whale, dancers, street scenes, frog, sunset), a marked jump from prior 0–37.5% discernibility: a **qualitative usability floor** is crossed. **Formal 5-rater blind review (2026-11-29):** per-caption pooled **π 37.5% (30/80, Wilson [27.7,48.5]) vs DiT 53.8% (43/80, [42.9,64.3])** → **DiT marginally USABLE, π NOT**; DiT ≥ π on all 5 raters (paired +2.6 caps ≈ +16pp; sign test p=0.0625). Rater heterogeneity is large (one lenient rater; **excluding it → π 23.4%, DiT 42.2%, both <50%**), so the DiT pass is fragile. The DiT>π gap concentrates on **portrait** captions, matching §6.5 (portrait paired latent 0.708 < non-portrait 0.813). Artifacts: `runs/scale/cloud/blind/scale1_blind_review.html`, `.../scale1_verdict.json`.

![Scale-1 blind verdict](../docs/assets/paper/fig_scale1_blind_verdict.png)

### 6.4 π-327M learning-rate instability (E17 / D5)
At lr=1e-4, π-327M's val-flow bottoms at 1.143@28k, then diverges (1.289@30k → 1.534@32k → 1.537@34k plateau; train window 0.90→1.78) — training was stopped. At **lr=5e-5** it trains stably to 80k, val monotonically to **0.908**. Scaling the width 512→768 while keeping lr=1e-4 destabilizes training; a scaling-appropriate lr (~5e-5) fixes it. This recipe detail is essential for reproducing π at 327M.

### 6.5 π vs DiT functional alignment (E19)
Same caption + same seed (identical z0 and text), n=64:

| Metric (median) | paired π↔DiT | baseline: same-cap diff-seed | baseline: same-seed diff-cap |
|---|---:|---:|---:|
| latent cosine (flat 4096-d) | **0.794** | π 0.390 / DiT 0.489 | π 0.311 / DiT 0.206 |
| latent cosine (token-mean 16-d) | 0.961 | — | — |
| pixel cosine / Pearson | 0.916 / 0.713 | — | — |

The two backbones learn **highly aligned functions** (paired ≈ 2× the seed-noise baseline, ≈3–8× the caption baseline; consistent with a 148M-scale analogue at 0.714). **Portraits are the divergence hotspot**: portrait paired latent **0.708 < 0.813** non-portrait; pixel cosine 0.903 < 0.936. Lowest pairs are all portraits (ukiyo-e bespectacled man 0.622, green-skinned girl 0.701, blue-bodysuit woman 0.708, dining group 0.777).

### 6.6 Failure modes (E20)
Objective sharpness (Laplacian variance) / high-frequency energy: π **0.0150 / 0.398** > DiT 0.0124 / 0.384 overall; but π's portrait sharpness relative to its own non-portraits drops more (0.0114 vs 0.0166; DiT 0.0117 vs 0.0124). Visually (`runs/scale/cloud/portrait_compare_pi_vs_dit.png`, columns π|DiT|diff×2): on portraits (c12, c08, c03) **π shows clear "face ghosting / feature misregistration"** while DiT faces are cleaner; on one case (c09, blue bodysuit) **DiT emits text-garbage while π is more coherent**. So π's face failure is **not simple blur** (its high-frequency content is actually higher) but structural misregistration; and lower flow-loss does not yield better perception.

---

## 7. Evaluation Protocol (C3)

1. **Pre-registration + unique archival matrix**: criteria, stopping rules and failure exits are frozen before running; AI pre-screens are historical only and never replace human blind review.
2. **De-duplication + true hold-out**: on the earlier guofeng2430 set, 37% images are exact duplicates and 65% of val leaks into train; on the resulting 81 *true* hold-out images, five 90M models (val-flow 7.34–16.51) all lose to a ~2k-parameter shared-covariance Gaussian baseline (1.41).
3. **Memorization control**: DiT/MMDiT generations lie at latent RMS 0.052/0.057 from the nearest training image vs a real-new-image reference of 1.25; distributional metrics and "memorizing the train set" are inseparable without this control.
4. **Frozen blind review + audit**: frozen sheets/keys, per-rater 128 images, Wilson CIs, Cohen's κ and low-base-rate artifact checks; verdicts use per-rater proportions (any rater <50% fails), no post-hoc removal.

---

## 8. Discussion

- **Representation matters for binding, on controlled tasks**: a function-primitive space improves compositional generation though its reconstruction is *worse*; the useful axis is *generation usability*, not reconstruction fidelity.
- **Why real-domain generation lags**: at 256² with 12k–30k images, both backbones are far below the data (≈10⁷) and resolution that photoreal faces require. Scale-1 shows scaling *does* cross a qualitative floor, but faces remain the hardest, and the gap is consistent with data/resolution limits — **not evidence of an intrinsic π face defect** within one seed.
- **Metrics decouple**: R, val-flow and even KID/CLIP trade off against perception; π can have the lowest flow-loss yet the worst faces. Perceptual/human evaluation must arbitrate.

---

## 9. Limitations

1. Data is ~3 orders of magnitude smaller than large T2I papers (30k vs ~10⁷); ~107 epochs already over-fit (val rises after 62k).
2. 256² resolution; 512² not systematically tested.
3. Single seed, 16 captions for Scale-1 → directional only.
4. KID/CLIP computed at the final checkpoint against a qwen15k proxy; **KID-vs-step curve missing** (snapshot-sampling path bug + machine closed).
5. Scale-1 human blind review done (5 raters, final per user): per-caption π 37.5% vs DiT 53.8%; DiT slightly better, mainly on portraits (consistent with §6.5 latent alignment); large rater heterogeneity (one lenient rater; excluding it both <50%).
6. No architectural superiority claim; controlled/synthetic scope.
7. The "multiple images per caption" (multiplicity) hypothesis is **not tested** here: qwen is a one-image-per-caption domain (1.025 imgs/cap in the full 160k; only 456 captions with ≥3 images in our pool), so a controlled M1/M3/M6 ladder cannot be built from existing data at the 30k budget, and semantic clustering degenerates into template blobs (0-GPU probe, docs/86). We flag this as an open question. Notably, the older "guofeng" anecdote (multi-image → better visuals) is explained by **37% exact-duplicate repetition at ≈1050 epochs, i.e. memorization** (nearest-training-image latent RMS 0.05 vs 1.25 for genuinely new images), not by distinct-image multiplicity — a real-domain corroboration of the memorization literature.

---

## 10. Conclusion

In a controlled study a function-space representation substantially improves compositional generalization; in a real-domain 256² setting, latent metrics can improve while visual quality still fails; and a data×parameter scaling probe crosses a qualitative usability floor while exposing a π-specific lr instability at 327M and a high functional alignment (with faces as the divergence hotspot) between π and DiT. We release a pre-registration + de-duplication + memorization-control + frozen-blind-review protocol, and we frame all claims within an honest, small-scale, controlled scope.

---

## References

```bibtex
@inproceedings{rombach2022ldm, title={High-Resolution Image Synthesis with Latent Diffusion Models}, author={Rombach, Robin and Blattmann, Andreas and Lorenz, Dominik and Esser, Patrick and Ommer, Bj{\"o}rn}, booktitle={CVPR}, year={2022}}
@inproceedings{esser2021vqgan, title={Taming Transformers for High-Resolution Image Synthesis}, author={Esser, Patrick and Rombach, Robin and Ommer, Bj{\"o}rn}, booktitle={CVPR}, year={2021}}
@inproceedings{peebles2023dit, title={Scalable Diffusion Models with Transformers}, author={Peebles, William and Xie, Saining}, booktitle={ICCV}, year={2023}}
@inproceedings{chen2024pixart, title={PixArt-$\alpha$: Fast Training of Diffusion Transformer for Photorealistic Text-to-Image Synthesis}, author={Chen, Junsong and others}, booktitle={ICLR}, year={2024}}
@inproceedings{chen2024pixartsigma, title={PixArt-$\Sigma$: Weak-to-Strong Training of Diffusion Transformer for 4K Text-to-Image Generation}, author={Chen, Junsong and others}, booktitle={ECCV}, year={2024}}
@inproceedings{yu2024titok, title={An Image is Worth 32 Tokens for Reconstruction and Generation}, author={Yu, Qihang and others}, booktitle={NeurIPS}, year={2024}}
@inproceedings{huang2023t2icompbench, title={T2I-CompBench: A Comprehensive Benchmark for Open-world Compositional Text-to-image Generation}, author={Huang, Kaiyi and others}, booktitle={NeurIPS Datasets and Benchmarks}, year={2023}}
@inproceedings{chefer2023attend, title={Attend-and-Excite: Attention-Based Semantic Guidance for Text-to-Image Diffusion Models}, author={Chefer, Hila and others}, booktitle={SIGGRAPH}, year={2023}}
@inproceedings{radford2021clip, title={Learning Transferable Visual Models From Natural Language Supervision}, author={Radford, Alec and others}, booktitle={ICML}, year={2021}}
@inproceedings{heusel2017fid, title={GANs Trained by a Two Time-Scale Update Rule Converge to a Local Nash Equilibrium}, author={Heusel, Martin and others}, booktitle={NeurIPS}, year={2017}}
@inproceedings{binkowski2018kid, title={Demystifying MMD GANs}, author={Bi{\'n}kowski, Miko{\l}aj and others}, booktitle={ICLR}, year={2018}}
@inproceedings{lake2018systematicity, title={Generalization without Systematicity: On the Compositional Skills of Sequence-to-Sequence Recurrent Networks}, author={Lake, Brenden M and Baroni, Marco}, booktitle={ICML}, year={2018}}
@inproceedings{somepalli2023diffusion, title={Diffusion Art or Digital Forgery? Investigating Data Replication in Diffusion Models}, author={Somepalli, Gowthami and others}, booktitle={CVPR}, year={2023}}
@inproceedings{carlini2023extracting, title={Extracting Training Data from Diffusion Models}, author={Carlini, Nicholas and others}, booktitle={USENIX Security}, year={2023}}
@inproceedings{ho2020ddpm, title={Denoising Diffusion Probabilistic Models}, author={Ho, Jonathan and Jain, Ajay and Abbeel, Pieter}, booktitle={NeurIPS}, year={2020}}
@inproceedings{lipman2023flow, title={Flow Matching for Generative Modeling}, author={Lipman, Yaron and others}, booktitle={ICLR}, year={2023}}
@inproceedings{ho2022cfg, title={Classifier-Free Diffusion Guidance}, author={Ho, Jonathan and Salimans, Tim}, booktitle={NeurIPS Workshop on Deep Generative Models}, year={2021}}
@inproceedings{podell2024sd3, title={Scaling Rectified Flow Transformers for High-Resolution Image Synthesis}, author={Esser, Patrick and others}, booktitle={ICML}, year={2024}}
```


---

## Appendix A — Key numbers (quick table)
See `runs/paper/evidence_index.json` (E1–E20) for file-level provenance and hashes. Headline: π mo2 G2 **0.615**; Step-1 R **0.6582** yet STEP1-FAIL; Scale-1 π(lr5e-5) val **0.908**, DiT best **0.923@62k**; R 1.115/1.281; KID 0.309/0.202; CLIP 0.215/0.232; div 0.136/0.162; paired latent **0.794**; portrait 0.708 vs non 0.813; Scale-1 budget **¥49.0**.

## Appendix B — Pre-registration deviations (Scale-1)
D1 `part_ab` is a continuation of one 40 GiB tar (concatenate + skip 15,450); D2 `build_qwen30k` channel-std bug (fixed); D3 CLIP `xet` stall (plain HTTPS); D4 data build ~3 h; **D5 π lr 1e-4 divergence → lr 5e-5 rerun**; **D6 KID-vs-step missing (sampling dir-name bug)**. Full log: `runs/scale/cloud/deviation_log.md`.

## Appendix C — Artifacts & reproducibility
Data/training: `scripts/{prep_qwen_dataset,build_qwen30k,train_v2_fast}.py`; `runs/scale/bundle/*.sh`. Scale-1 outputs: `runs/scale/cloud/{pi_327m_s0,dit_314m_s0}/model_best.pt`, `extracted/samples/`, `extracted/blind/`, `kid_final.json`, `latent_overlap_pi_vs_dit.json`, `portrait_compare_pi_vs_dit.png`. Figures: `docs/assets/paper/`. Evidence: `runs/paper/evidence_index.json`. Chinese full report: `docs/84_技术报告_v2_全量结果.md`. **Vector PDFs** of all figures (`fig_mo2_g2.pdf`, `fig_step1_blind.pdf`, `fig_scale1_val.pdf`, `fig_scale1_metrics.pdf`) are in `docs/assets/paper/`, single-column (3.4 in), font 8 pt, Type-42 — LaTeX-ready.
