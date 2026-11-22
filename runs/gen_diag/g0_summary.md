# G0 零训练生成诊断摘要（mo2 128²）

> 生成时间：2026-11-21T19:51:51+08:00　脚本：`scripts/diag_generator_g0.py`

> 只读 ckpt 的零训练诊断；非预注册正式实验。

## 配置

- 数据：`data/prepared/mo2_128_*`；test_seen 40 场景（G1 口径）、test_heldout 40 场景（G2 口径）
- 生成：steps=60，cfg=3.0，res=128，SceneJudge(res=128)
- 生成器 ckpt：`runs/controlled_bench/gens/128/{pi_t,tvae}_s0..s4/gen.pt`；tokenizer：`tokenizers/128/pi_t/tokenizer.pt`、`tokenizers/128/tvae/tvae_ae.pt`
- 设备：NVIDIA GeForce RTX 4060 Laptop GPU（2.8.0+cu128）

## G0-a text-swap（π-T / T-VAE 各 5 训练 seed × 5 生成 seed × 40 test_seen）

三种文本：orig / shape-swap（两物体 shape+1 mod 4）/ color-swap（两 hue+3 mod 10）；同 seed 同噪声。`shape_acc`/`hue_acc` 为**对请求标签**的双物体全对率。

> ⚠️ 混淆：mo2_128 是 v2 systematicity 划分（每 hue 只与 2 个 shape 共现）。shape+1 后 30/40 场景至少一个物体的请求组合是 **counter（训练不可见）**；因此同时报 `shape_acc_can`（请求组合是 canonical）与 `shape_acc_cnt`（counter）。**看文本跟随应看 can 列；cnt 列衡量组合泛化能力。**

| arm | 条件 | shape_acc | hue_acc | shape_acc_can(左/右) | shape_acc_cnt(左/右) | shape_keep_old | hue_keep_old |
|---|---|---:|---:|---:|---:|---:|---:|
| pi_t | orig | 0.933 ± 0.012 | 1.000 ± 0.000 | 0.983/0.950 | —/— | 0.933 ± 0.012 | 1.000 ± 0.000 |
| pi_t | shape_swap | 0.332 ± 0.034 | 1.000 ± 0.000 | 0.960/0.938 | 0.168/0.178 | 0.000 ± 0.000 | 1.000 ± 0.000 |
| pi_t | color_swap | 0.324 ± 0.031 | 1.000 ± 0.000 | 0.983/0.882 | 0.174/0.151 | 0.324 ± 0.031 | 0.000 ± 0.000 |
| tvae | orig | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000/1.000 | —/— | 1.000 ± 0.000 | 1.000 ± 0.000 |
| tvae | shape_swap | 0.525 ± 0.096 | 0.980 ± 0.033 | 1.000/1.000 | 0.413/0.410 | 0.000 ± 0.000 | 0.980 ± 0.033 |
| tvae | color_swap | 0.558 ± 0.079 | 0.988 ± 0.017 | 1.000/1.000 | 0.541/0.426 | 0.558 ± 0.079 | 0.000 ± 0.000 |

**G0-a 核心：shape-swap 下每个训练 seed 的 shape 指标**（每格 = 5 生成 seed 均值）

| arm | 指标 | s0 | s1 | s2 | s3 | s4 | mean±sd (5 seeds) |
|---|---|---:|---:|---:|---:|---:|---:|
| pi_t | shape_acc@swapped | 0.340 | 0.365 | 0.350 | 0.330 | 0.275 | 0.332 ± 0.034 |
| pi_t | shape_acc_can(左) | 0.952 | 0.981 | 0.952 | 0.962 | 0.952 | 0.960 ± 0.012 |
| pi_t | shape_acc_cnt(左) | 0.211 | 0.211 | 0.211 | 0.158 | 0.053 | 0.168 ± 0.069 |
| pi_t | shape_keep_old | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 ± 0.000 |
| tvae | shape_acc@swapped | 0.500 | 0.685 | 0.530 | 0.435 | 0.475 | 0.525 ± 0.096 |
| tvae | shape_acc_can(左) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 ± 0.000 |
| tvae | shape_acc_cnt(左) | 0.263 | 0.632 | 0.368 | 0.484 | 0.316 | 0.413 ± 0.147 |
| tvae | shape_keep_old | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 ± 0.000 |

## G0-b CFG sweep（π-T s0 / T-VAE s0，seed 0，40 seen + 40 heldout）

| arm | cfg | G1_both(seen) | G1_shape | G1_hue | G2_both(heldout) | G2_shape | G2_hue |
|---|---:|---:|---:|---:|---:|---:|---:|
| pi_t | 1 | 0.950 | 0.950 | 1.000 | 0.100 | 0.100 | 1.000 |
| pi_t | 2 | 0.925 | 0.925 | 1.000 | 0.150 | 0.150 | 1.000 |
| pi_t | 3 | 0.925 | 0.925 | 1.000 | 0.175 | 0.175 | 1.000 |
| pi_t | 5 | 0.925 | 0.925 | 1.000 | 0.200 | 0.225 | 0.975 |
| pi_t | 7 | 0.925 | 0.925 | 1.000 | 0.250 | 0.275 | 0.975 |
| tvae | 1 | 1.000 | 1.000 | 1.000 | 0.100 | 0.300 | 0.800 |
| tvae | 2 | 1.000 | 1.000 | 1.000 | 0.175 | 0.300 | 0.875 |
| tvae | 3 | 1.000 | 1.000 | 1.000 | 0.300 | 0.400 | 0.900 |
| tvae | 5 | 1.000 | 1.000 | 1.000 | 0.500 | 0.600 | 0.900 |
| tvae | 7 | 1.000 | 1.000 | 1.000 | 0.625 | 0.700 | 0.925 |

## G0-d latent intervention（shape probe 类别方向 → decode）

probe：真实 train latent 上 StandardScaler+LogisticRegression；方向 d_c=mean_c−global_mean，按平均类间距离归一化；alpha∈{0.5,1,2}。指标为 40 个 test_seen 场景均值（再跨 5 训练 seed 聚合）。

| arm | probe | train | val(test) | generated-latent |
|---|---|---:|---:|---:|
| pi_t | left_shape | 1.000 | 1.000 | 0.995 |
| pi_t | right_shape | 1.000 | 1.000 | 1.000 |
| pi_t | left_hue | 1.000 | 1.000 | 1.000 |
| tvae | left_shape | 1.000 | 1.000 | 1.000 |
| tvae | right_shape | 1.000 | 1.000 | 1.000 |
| tvae | left_hue | 1.000 | 1.000 | 1.000 |

**目标类 = (probe 基线预测 + 1) % 4（反事实可控性）**

| arm | alpha | probe_follow | decoded_follow | decoded_changed | right_shape_unchanged | left_hue_unchanged | shape_acc_requested |
|---|---:|---:|---:|---:|---:|---:|---:|
| pi_t | 0.5 | 0.105 | 0.020 | 0.030 | 1.000 | 1.000 | 0.955 |
| pi_t | 1.0 | 0.480 | 0.190 | 0.290 | 0.975 | 1.000 | 0.695 |
| pi_t | 2.0 | 1.000 | 0.515 | 0.630 | 0.900 | 0.870 | 0.370 |
| tvae | 0.5 | 0.000 | 0.000 | 0.000 | 1.000 | 1.000 | 1.000 |
| tvae | 1.0 | 0.625 | 0.250 | 0.250 | 1.000 | 1.000 | 0.750 |
| tvae | 2.0 | 1.000 | 1.000 | 1.000 | 1.000 | 0.825 | 0.000 |

**目标类 = 文本请求的 left_shape**

| arm | alpha | probe_follow | decoded_follow | decoded_changed | right_shape_unchanged | left_hue_unchanged | shape_acc_requested |
|---|---:|---:|---:|---:|---:|---:|---:|
| pi_t | 0.5 | 1.000 | 0.950 | 0.035 | 1.000 | 1.000 | 0.950 |
| pi_t | 1.0 | 1.000 | 0.950 | 0.035 | 1.000 | 1.000 | 0.950 |
| pi_t | 2.0 | 1.000 | 0.850 | 0.150 | 0.925 | 1.000 | 0.850 |
| tvae | 0.5 | 1.000 | 1.000 | 0.000 | 1.000 | 1.000 | 1.000 |
| tvae | 1.0 | 1.000 | 1.000 | 0.000 | 1.000 | 1.000 | 1.000 |
| tvae | 2.0 | 1.000 | 1.000 | 0.000 | 1.000 | 0.925 | 1.000 |

基线（alpha=0）：pi_t: left shape_acc=0.985；tvae: left shape_acc=1.000

## G0-e attention / slot（π-T s0）

- 方法：联合 self-attention 的 text-query→slot-key 子矩阵：forward hook 捕获每个 Block.attn.qkv 的输入，用同一组投影权重重算 attention logits；head 平均；t∈{0.3,0.6,0.9} 在最终生成 latent 上回放
- caveat：未改模型代码；Attention.forward 不返回权重，这里是重算的近似；只回放 3 个 timestep、head 平均，不是全采样轨迹统计。左右 slot 用生成 latent 的 μ_x<0 划分（π-T 特有）。MMDiT 是 text+slot 拼接后的联合注意力，不是独立 cross-attention 模块。
| token 组 | share→左 slot | attention 加权 μ_x |
|---|---:|---:|
| left_phrase | 0.245 ± 0.010 | 0.209 |
| right_phrase | 0.200 ± 0.006 | 0.227 |
| left_hue | 0.250 ± 0.012 | 0.206 |
| left_shape | 0.242 ± 0.008 | 0.210 |
| right_hue | 0.186 ± 0.006 | 0.237 |
| right_shape | 0.211 ± 0.006 | 0.218 |
- 左短语−右短语 的"左 slot 质量占比"配对差：0.046 ± 0.008（n=40，正值占比 0.80）
- 每 block Δ(left−right)：b0=-0.007，b1=-0.018，b2=+0.114，b3=+0.155，b4=+0.139，b5=+0.068，b6=+0.067，b7=+0.020
- slot：K=32，μ_x<0 占比 0.279，有效 slot 数（能量熵）=28.7

## 关键读法（自动生成）

- **G0-a**：shape-swap 后双物体 shape_acc：π-T 0.332、T-VAE 0.525（orig 分别 0.933 / 1.000）。按请求组合拆分（左/右）：canonical 目标 π-T 0.960/0.938、T-VAE 1.000/1.000；counter 目标 π-T 0.168/0.178、T-VAE 0.413/0.410。**即两臂都能跟随 shape 词生成 canonical 组合（≈0.94–1.00），失败集中在训练不可见的 (hue,shape) counter 组合；π-T 的 counter 泛化显著弱于 T-VAE。** color-swap 下 hue 跟随率 π-T 1.000 / T-VAE 0.988，但 shape_acc 仍只有 0.324 / 0.558，说明 hue 词可以自由改、shape 输出却被该 hue 的 canonical 形状锁死（或强纠缠）。
- **G0-b**：cfg 1→7：π-T G2 0.100→0.250（G1 0.950→0.925）；T-VAE G2 0.100→0.625（G1 1.000→1.000）。**提高 CFG 对 T-VAE 的 heldout shape 是强杠杆，对 π-T 只有有限帮助（G2 仍 ≤0.25）。**
- **G0-d**：shape probe 的真实 latent val/test 均 1.000（两臂），generated latent 上 shapeL 也≈1.00→ latent 已含 shape 信息。alpha=2 类别方向：T-VAE decoded follow 1.000、右物体保持 1.000；π-T decoded follow 0.515、右物体保持 0.900。π-T 按目标类别 follow（class0..3）= 0.78/1.00/0.00/0.55，类别依赖明显；T-VAE = 1.00/1.00/1.00/1.00。
- **G0-e**：左短语→左 slot 质量占比 0.245 vs 右短语 0.200（配对差 +0.046±0.008，正值场景 0.80）；mid blocks（2–4）b2=+0.114、b3=+0.155、b4=+0.139。**存在弱左右绑定信号（主要在中层），但文本→slot 的分化很小，与 G2 的左右/组合绑定失败一致。**

## 产物

- `runs/gen_diag/g0_diagnostics.json`（全部数字 + meta：ckpt/seeds/n/steps/cfg）
- `runs/gen_diag/g0_summary.md`（本文件）
- `runs/gen_diag/g0a_*_grid.png`、`g0b_*_cfg_grid.png`、`g0d_*_intervention_grid.png`（中间图）
