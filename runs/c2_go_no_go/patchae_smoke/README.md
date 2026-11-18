# Patch AE 256² 基线 · 冒烟记录

> 日期：2026-11-15 凌晨　｜　任务：docs/49 C2 Go/No-Go 的 8×8 patch AE 基线（task-2）
> 状态：**仅冒烟完成，未启动正式训练**（GPU 排程由 Lead 统一决定）

## 1. 实现核对

| 项 | 实现 |
|---|---|
| 模型文件 | `pi/models/patch_ae_256.py` → `PatchAE256` / `PatchAE256Config` |
| 训练入口 | `scripts/train_patch_ae_256.py` |
| token 网格 | `grid_h=grid_w=8`，`n_tokens=64`，每个 token 覆盖 32×32 px（256² = 8×8 grid） |
| 编码器 | 256→128→64→32→16→8：5 级 stride-2 conv + GroupNorm + SiLU + 残差块；末端 3×3 conv 投到 `latent_ch` |
| 解码器 | 从 `(B,64,latent_ch)` token reshape 成 8×8 特征图 → ResBlock → 5 级 nearest 2× 上采样 8→16→32→64→128→256 → 3×3 conv → sigmoid |
| encoder skip | **无**。`decode(tokens)` 只接收 token，CPU 验证 `decode(torch.zeros(1,64,64))` 可独立输出 (1,3,256,256) |
| 接口 | `encode(x) -> (B,64,latent_ch)`；`decode(tokens) -> (B,3,256,256)`；`forward(x)` |
| latent_ch | 可配 16 / 32 / 64（对应 RD 预算 1024 / 2048 / 4096 维） |
| width | 可配，默认 64；每级最多 4×width 通道 |

## 2. 参数量（纯 CPU 实例化统计，无 GPU / 无数据加载）

| 配置 | 总参数 | encoder | decoder | latent 维 |
|---|---:|---:|---:|---:|
| C2 tokenizer（对照，K=256,d=16） | 4.970M | — | — | 4096 |
| patchAE256 · `latent_ch=64, width=48` | **5.434M** | 3.866M | 1.568M | 4096 |
| patchAE256 · `latent_ch=64, width=64` | **9.555M** | 6.819M | 2.735M | 4096 |
| patchAE256 · `latent_ch=32, width=64` | 9.407M | 6.746M | 2.662M | 2048 |
| patchAE256 · `latent_ch=16, width=64` | 9.334M | 6.709M | 2.625M | 1024 |

> 公平性备注：docs/49 §2 要求 C2 与 patch AE 参数量 ±25% 内（以 C2 当前 4.970M 计 =
> 3.73–6.22M）。**width=48（5.43M，+9.3%）满足**；width=64（9.56M，+92%）不满足。
> 正式训练若严格按协议，建议 width=48；若 C2 侧后续加宽到≈9.5M，则 width=64 可用。

## 3. 冒烟配置与结果

命令（已执行）：

```powershell
python scripts/train_patch_ae_256.py --smoke --steps 300 --batch 4 --limit 128 `
  --out D:\Pi\runs\c2_go_no_go\patchae_smoke
```

- 数据：`runs/c2_go_no_go/images_256.npy`（已验证 15,000×256×256×3 uint8、与 manifest 像素一致）
- train = split_v2 train 前 128 张；val = split_v2 val 前 256 张
- 模型：`latent_ch=64, width=64`（9.555M 参数，4096 维）
- 优化：AdamW lr 5e-4 / wd 0.01，cosine，warmup 按冒烟步数缩放；batch 4；bf16 autocast；grad clip 1.0
- 耗时：27.3 s → **10.99 it/s**；**峰值显存 1230.3 MB**（RTX 4060 Laptop 8GB）

val PSNR 轨迹（逐图均值 ± std / pooled MSE-PSNR）：

| step | val PSNR mean±std (dB) | pooled (dB) | train loss |
|---:|---:|---:|---:|
| 100 | 14.404 ± 2.254 | 13.840 | 0.2464 |
| 200 | 15.205 ± 2.503 | 14.540 | 0.1867 |
| 300 | **15.480** ± 2.647 | 14.756 | 0.1656 |

> **仅 300 步 / 128 张图的冒烟，远未收敛**，15.48 dB 不能作为质量结论；
> `recon_grid.png` 此时仍是均值色块（正常）。正式训练 12k 步才有意义。

产物：

- `patchae_smoke/summary.json`（参数量 / it·s⁻¹ / 峰值显存 / best PSNR）
- `patchae_smoke/train_log.csv`
- `patchae_smoke/patchae_best.pt`、`patchae_last.pt`
- `patchae_smoke/recon_grid.png`

## 4. 正式训练建议（供 Lead 排程）

1. **width 二选一**：严格参数量公平 → `width=48`（5.43M，与 C2 4.97M 同档）；若 C2 同步加宽 → `width=64`。
2. **RD 三档**：`latent_ch=16 / 32 / 64`，其余超参完全一致；主判据点 `latent_ch=64`（4096 维）。
3. **步数/批大小**：12,000 步（按协议止损条款可延到 20,000）；等效 batch=16，8GB 卡显存不足时用梯度累积（如 batch 8 × 2）保持等效 batch=16。
4. **优化**：AdamW lr 5e-4、wd 0.01、cosine、warmup 500、bf16 autocast（forward）、grad clip 1.0、seed 0（边界时 seed 1 复测）。
5. **监控**：每 500 步在 val 前 256 张算逐图 PSNR mean/std + pooled，保存 best/last（脚本已内置）。
6. **注意**：batch=16 的短探针在与其他 GPU 任务并行时 OOM 过一次（未得到干净测量）；正式 batch 请按 Lead 的统一排程执行。

## 5. 复现命令（正式）

```powershell
# 4096 维主配置（width 按公平性二选一）
python scripts/train_patch_ae_256.py --latent_ch 64 --width 48 `
  --steps 12000 --batch 16 --lr 5e-4 --seed 0 `
  --out D:\Pi\runs\c2_go_no_go\ckpt_patchae_8x8_c64_w48

# 1024 / 2048 维预算点
python scripts/train_patch_ae_256.py --latent_ch 16 --width 48 --steps 12000 --batch 16 --out ...\ckpt_patchae_8x8_c16
python scripts/train_patch_ae_256.py --latent_ch 32 --width 48 --steps 12000 --batch 16 --out ...\ckpt_patchae_8x8_c32
```
