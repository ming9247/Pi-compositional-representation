# Scale-1 执行偏差日志（docs/82 v1.0）

日期：2026-11-27　｜　机器：Cephalon RTX4090 24GB，mission 2126262152618827776

## D1 — 数据分片：part_ab 是大 tar 的续段，不是独立 tar
- 现象：`tarfile.open(part_ab)` 报 `ReadError: invalid header`。
- 核实：`part_aa` 偏移 257 处 magic=`ustar`（合法 tar 头）；`part_ab` 处为 `47 47 61…`（非 ustar）。两者均恰好 20 GiB。→ 数据集是**一个 40GiB tar 按 20GiB 切的两段**，part_ab 是字节续段。
- 处理：`cat part_aa part_ab > diffusion_db.full.tar`，用 `prep_qwen_dataset.py --skip_n_images 15450` 跳过 A 已用前 15450 张，取下一批 15000 建 `qwen30k_b`。
- 影响：A（qwen15k）与 B（qwen30k_b）图片不重叠；30k = 15k+15k，prompt-disjoint 24k/3k/3k（build_qwen30k 重切分，seed0）。不改变 docs/82 的“30k 数据”口径。

## D2 — build_qwen30k manifest 通道统计 bug（已修，关键）
- 现象：训练第 1 步即 loss=NaN。
- 根因：`build_qwen30k.py` 统计 `latent_channel_mean/std` 时**漏除以像素数 H*W**：mean 被放大约千倍、var 变负→std 被 clamp 成 0 → 训练 `(L-mean)/std` 除零 → NaN。
  - 实测 latents.npy 本身正确（mean≈[0.12,-0.57,0.26,0.29]、std≈[0.90,1.08,0.83,0.71]、无 NaN），仅 manifest 统计错误。
- 处理：用 `scripts/fix_qwen30k_manifest.py` 按正确公式重算并覆盖 `runs/real/qwen30k/manifest.json`：
  - 修后 mean≈[0.1167,-0.5680,0.2551,0.2854]、std≈[0.9033,1.0795,0.8278,0.7047]（与 qwen15k 一致）。
  - 已修 `build_qwen30k.py` 源码（denom = cnt*H*W）。
- 验证：修后 π b32 60 步 smoke loss 1.94→1.53 单调下降、无 NaN；正式 200 步 smoke loss 1.94→1.36、val 1.99、peak 9.72GB、RESULT OK。

## D3 — CLIP 权重下载 xet 卡死 → 改 plain HTTPS + 只取需要文件
- 现象：`HF_HUB_ENABLE_HF_TRANSFER` 失效（新版走 xet），snapshot 全格式下载（bin+safetensors+tf ≈6.8GB）在 ~535MB 处卡死。
- 处理：`HF_HUB_DISABLE_XET=1` + `allow_patterns=['*.json','*.txt','*.safetensors']` 只取单份 1.7GB 权重；CLIP 文本编码复用时 ~1400 img/s。

## D4 — 数据构建墙钟超预估
- 预估 ~1.5h，实际 ~3h（跨 10:33–13:18 UTC）。原因：D1/D3 + VAE 编码 ~20 img/s（batch 64 无提速，FLOPs/PIL 受限）。
- 预算影响：数据阶段 ≈3h ≈ ¥5.7；仍在 docs/82 ≤¥50 内。

## D5 — π_v2a 327M 在 lr1e-4 下发散（关键，已提前停）
- 现象：π-327M b32 lr1e-4 训练，val-flow 在 **28k 触底 1.1433（best）后反转上行**：30k 1.2894 → 32k 1.5343 → 34k 1.5372（高位平台）；同期训练窗口 loss 0.90→1.78。判定为**训练不稳定/发散**，非 dropout 噪声（dropout 只影响训练窗口，val 用固定噪声）。
- 处理：在 ~34k 提前停止 π（不浪费到 80k），保留并回传 `pi_327m_s0/model_best.pt`（best@28k, val 1.1433）与 `snap_20000.pt`；π 的 "80k" 实际只到 best@28k。
- 假设原因：327M（w768）相对 M3 的 148M（w512）lr 偏大；scaling law 常用 lr∝1/√width → 建议 π 用 **~5e-5** 重跑。`--resume` 无法改 lr（opt+sched 状态会覆盖），需从头重跑。
- 影响：π 臂为"至 28k 的 best"，非 80k；DiT 臂按计划跑满 80k（1e-4 稳定）。docs/83 将如实记录该不稳定性与 π/DiT 不同步数的事实。

## 训练配置（与 docs/82 一致，偏离=0）
- 单卡 4090；串行 π_v2a 327.10M（w768 d24 h12，bounded+geo_cap）→ dit 314.46M（w768 d24 h12）。
- b32 / bf16 / lr1e-4 / EMA0.9995 / patch2 256token / grad_checkpoint；`--val_every 2000 --val_batch 16`；`--ckpt_every 20000 --snap_every 20000`（EMA model 格式快照，可直接采样）；80k/臂，`--max_hours 11`。
