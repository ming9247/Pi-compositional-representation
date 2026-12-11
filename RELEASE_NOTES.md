# Pi — v4 (paper preprint + code)

Controlled study of **compositional image representation** for text-to-image generation,
holding data / generator / capacity fixed and varying only the representation and its factorization.

## Paper
- **Title:** What Makes an Image Representation Compositional? A Controlled Study with Honest
  Negatives, a Resolution-to-Factorization Story, and a Real-Domain Floor Probe
- **Preprint (paper DOI):** [10.5281/zenodo.25082892](https://doi.org/10.5281/zenodo.25082892)
- **PDF:** built from `docs/arxiv/main.tex` (Overleaf / pdfLaTeX). Source + 9 figures in `docs/arxiv/`.
- **Full narrative:** `docs/115_论文定稿_v4_arXiv.md`; **architecture spec:** `docs/114_Pi完整架构_定稿.md`.

## Code
- `pi/` — backbone & tokenizer modules (factorized **A2-CB** tokenizer, Pi function-primitive arms,
  `set_gen`, `latent_func`).
- `scripts/` — training, evaluation, diagnostics, and figure-generation scripts.
- `docs/` — experiment narrative (Chinese) + paper v4 + architecture master spec.
- `CITATION.cff`, `LICENSE` (MIT), `.zenodo.json`.

## Reproduce
Large arrays, datasets, and model weights are excluded (see `.gitignore`); regenerate via
`scripts/train_*.py` and the `data/` builders. Metric JSONs under `runs/**` are kept as provenance.

## Cite
- **Paper DOI:** 10.5281/zenodo.25082892
- **Code DOI:** minted by Zenodo for this release.
