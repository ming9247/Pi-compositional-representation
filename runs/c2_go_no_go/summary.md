# C2 Go/No-Go summary

| tag | type | total dims | content dims | params M | PSNR mean | PSNR pooled | latency median ms |
|---|---|---:|---:|---:|---:|---:|---:|
| c2_k256_d16 | c2 | 4096 | 2816 | 6.377 | 24.264 | 22.802 | 7.095550012309104 |
| c2_large_k256_d16 | c2 | 4096 | 2816 | 26.255 | 25.046 | 23.499 | 14.187827706336975 |
| patchae_8x8_c64 | patchae | 4096 | 4096 | 5.434 | 25.154 | 23.651 | 3.758950042538345 |

## Paired bootstrap (C2 - patchAE, same budget)

- c2_k256_d16 vs patchae_8x8_c64 @ 4096: Δ=-0.890 dB, 95% CI [-0.967, -0.764], n=512
- c2_large_k256_d16 vs patchae_8x8_c64 @ 4096: Δ=-0.108 dB, 95% CI [-0.181, +0.012], n=512
