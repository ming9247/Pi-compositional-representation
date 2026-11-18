# docs/51 v1.0 预注册协议 · 独立审计（task-3）

> 审计人：protocol-auditor（独立于 docs/51 作者）
> 日期：2026-11-15
> 审计对象：[docs/51_NO-GO分支_F1_VAE特征集合生成器_预注册.md](../../docs/51_NO-GO分支_F1_VAE特征集合生成器_预注册.md)（v1.0 草案，219 行）
> 交叉依据：[docs/43_架构下一步路线图.md](../../docs/43_架构下一步路线图.md) §6/§11、[docs/50_C2重建GoNoGo_结果.md](../../docs/50_C2重建GoNoGo_结果.md) §9、[docs/49_C2重建GoNoGo_预注册.md](../../docs/49_C2重建GoNoGo_预注册.md)、[docs/47_阶段审查_20k之后_30k还是转下一步.md](../../docs/47_阶段审查_20k之后_30k还是转下一步.md) §4.2、[docs/48_B0_C_A30执行结果与裁决.md](../../docs/48_B0_C_A30执行结果与裁决.md)
> 审计方式：静态审计 + 只读代码/产物核验（`pi/models/set_gen.py`、`git diff -- pi/models/arms_v2.py scripts/train_v2_fast.py`、`scripts/_setgen_smoke.py`、`scripts/_setgen_bench.py`、`scripts/_b0_quality_floor.py`、`scripts/sample_v3.py`、`scripts/eval_protocol_v2.py`、`scripts/eval_kid_clip.py`、`scripts/audit_vae_fallback.py`、`runs/setgen_prep/*`）。未运行正式训练/Phase C，未修改 docs/51 或任何代码。

---

## 0. 结论先行

**结论：需修订后冻结（不可按 v1.0 直接冻结）。共 17 条 must-fix（M1–M17）。**

一句话理由：**L1/L3/L4/L5 的本地门可以执行且现有 smoke 均 PASS，但 C1 的正式测量仍踩在训练监控集上、C1 单 seed 的 0.005 非劣界小于已实测 seed 噪声、S/G 两臂在初始化/数据顺序/噪声上并未真正对齐、C3 的 caption/参考集与指标实现没有对应脚本；另有训练配方、L7 预算和冻结清单与代码/产物不一致。** 这些问题不解决，Phase C 的 Δ_val、CMMD/KID 与最终 GO/NO-GO 都可以被实现细节或选择偏差左右。

| 审计面 | 结论 | 摘要 |
|---|---|---|
| A. 口径可执行性 | **需修订** | L1/L3/L4/L5 可执行；C1/C2/C3 多处“无对应脚本”或统计口径未闭合 |
| B. 科学有效性 | **需修订** | S/G 不是严格单变量；C1 的 0.005 单 seed 界不可识别；C3 的参考集/caption 设计与 G2 优势轴有坑 |
| C. 与 docs/43 §11 / docs/50 §9 一致性 | **基本通过，但有两处措辞越界** | 未误启动 C3 Gaussian/D2/D3；§8.1 把 C2 的 NO-GO 写成“否定函数基元表征”，与 docs/49 §5 的诚实边界冲突 |
| D. 本地门与实测一致性 | **基本通过，L7 需修订** | L2 27.0 门槛低于实测 27.447（合理但“预期≈27.7”写错）；L3–L6 smoke 覆盖合格；L7 只测了 b4、未含 optimizer/EMA、无 4090 实测 |
| E. 冻结清单/复现路径 | **需修订** | protocol/代码/关键数据全部 untracked；§7 清单缺 text_emb.npz、eval_caps、评测脚本、VAE 权重等；pilot 未标为非正式 |

---

## 1. A. 口径可执行性逐条（PASS / 需修订 / 无脚本）

### 1.1 Phase L

| 门 | 判定 | 证据 | 说明 |
|---|---|---|---|
| **L1 · 数据** | **PASS（可执行）** | [`latent_audit.json`](data/latent_audit.json) 的 17 项检查全 PASS：`latents` shape `[15000,4,32,32]`、dtype float16、文件字节数精确、`images_256` `[15000,256,256,3]` uint8、split 12000/1500/1500、两两 overlap 0、union 15000、全量无 NaN/Inf；`patchify`→`unpatchify` max abs diff = 0.0 | `scripts/audit_vae_fallback.py` 已实现；L2 的 decode 复核了 latent 行序与 `images_256` 对齐 |
| **L2 · VAE 参考** | **PASS（可执行），文案需修订** | [`vae_ref_512.md`](data/vae_ref_512.md) line 7–12：val[256:768] 512 张 **27.4470 ± 0.1841 dB**；val[:256] 27.5933；val64 27.7465（与 docs/50 的 27.7464 差 +0.0001）；`vae_ref_512.json` 有逐图 PSNR | `scripts/audit_vae_fallback.py` 可执行；但 docs/51:25 的“预期 ≈27.7”与实测 val512 27.447 不一致（见 N1） |
| **L3 · 代码** | **PASS（可执行）** | [`smoke.json`](smoke/smoke.json)：L3a `v[2,64,64]` finite、83 个梯度张量全 finite；L3b 三组 width/depth 参数量差：128/4 0.780%、384/8 0.507%、560/12 0.352%，均 <±2% | 覆盖 forward/backward/参数匹配；未覆盖 `setgen_nogeo` 但 S0 非主门 |
| **L4 · 置换等变** | **PASS（可执行）** | `smoke.json` L4：`max_abs_diff_shared_mu_sigma=2.38e-7`、`max_abs_diff_batched_mu_sigma=2.38e-7`，threshold 1e-4；`fourier_absmax=0.175`、`output_absmax=1.56` 非零 | 测试本身通过；但“联合置换”是任何 slot-wise 模型都满足的弱性质，见 A/B 的语义问题 |
| **L5 · 几何健康** | **PASS（可执行）** | `smoke.json` L5：bias `[1,1,64,64]`、finite、对称 max 0、对角 max 0；σ=0.5（init）、bias_scale=0.1，范围检查通过；clamp 极端值通过；init μ=grid | 检查的是 init/参数范围；公式与代码 σ 处理不一致见 M17 |
| **L6 · 过拟合 smoke** | **PASS（可执行）** | `smoke.json` L6：真实 qwen15k train 前 8 张、w128/d4、300 步、batch8、lr2e-3；first10 mean `1.7426`、last50 mean `0.6527`，ratio `0.3745` < 0.5；loss 全 finite | 只证明“接线+能优化”，不证明几何/文本路径或正式 w560/d12 稳定性（见 D） |
| **L7 · 算力预算** | **需修订（测量口径不成立）** | [`bench_local.json`](smoke/bench_local.json)：w560/d12 **batch4** dit median 49.17 ms/it、setgen 51.40 ms/it、peak 729/734 MB；`_setgen_bench.py:101-103` 的 4090 数值只是 `4060 数值 ÷4/÷5`；脚本注释 `:202` “fwd+bwd only（不含 optimizer.step）”；docs/51:30 却写“20k 步/臂 ≤1.0h、正式包 ≤4 GPU·h”，docs/51 §6 又写“单 4090 0.6–0.8h/臂” | 没测正式 batch32/optimizer/EMA，也没有 4090 实测；详见 M14 |

### 1.2 Phase C

| 门 | 判定 | 证据/缺口 | 说明 |
|---|---|---|---|
| **C1 · val 轴** | **需修订（主测量无脚本）** | docs/51:38 明确“在 `val[:256]` 上固定噪声/时间步计算”；但 `train_v2_fast.py:219-228` 的 `split_json` 直接使用整个 `sp['val']`（1500 张），没有 `--val_limit`/`--val_offset`；`eval_val_raw` 只在训练进程内部可用，且 `:340-347` 用固定 seed 20240101 的随机 z0/t（不是“固定 t 网格”），`val_batch` 默认 64 会改变随机序列；`model_best.pt` 是 `:366-375` 的 EMA 权重，不是 docs/51:149 的 raw | 见 M3/M6；C1 需要独立的 `scripts/eval_val_flow.py` 或 trainer 加 split slice 选项 |
| **C2 · 质量地板** | **需修订（R/盲看口径未闭合）** | docs/51:46 的 R 与 `_b0_quality_floor.py:40-57` 的实际公式有差别：脚本的 cross 是“同一 seed 下跨 caption 两两”，same 是“同 caption 内所有 4-seed 两两”，两者合并后取中位；docs/47:177-181 又写“先按 caption 求跨 caption 平均、再除以同 caption 4-seed 平均、最后对 caption 取中位”；docs/51:48 要求盲看 64 图/臂“4 caption × 16 seed”，但 C2 只生成 32 caption × 4 seed（128 图/臂），4×16 不可由这 128 张组成 | 见 M7；`_b0_quality_floor.py:57` 在 same 中位数为 0 时返回 `ERROR`，docs/51 的 PASS/GRAY/FAIL 没有 ERROR 的归档 |
| **C3 · 正式生成对照** | **需修订（caption/参考/指标均不闭合）** | docs/51:58 的 512 图/臂是 32 caption×16 seed，参考集却是 `val[256:768]` 512 张（512 条不同 prompt）。`eval_caps_v2.json` 的 32 条 caption 在 `caps_v2.json` 的索引为 `[1,569,...,14230]`，映射到 `split_v2['val']` 的位置为 `[0,46,...,1426]`：**6 条在 val[:256]、11 条在 val[256:768]、15 条在 val[768:1500]**——32 条中只有 11 条与参考集的 512 条 caption 重合。其余：CFG/steps 选择无定义、无泄漏说明；`pi/eval/metrics.py` 根本不是图像 CMMD/KID（是 3D Shapes 因子度量）；`eval_protocol_v2.py` 只有 CMMD 且 bootstrap 是 image-level；`eval_kid_clip.py` 只有 KID-CLIP、无 CI、默认用整个 val | 见 M8/M9/M10/M11；C3 按当前文字无法唯一执行 |

### 1.3 “没有对应脚本”的判据清单

1. **C1 的正式 val-flow-loss**：`train_v2_fast.py` 的 `eval_val_raw` 无法在训练结束后、用指定 `val[256:768]` 对两个 ckpt 重算；没有独立脚本。
2. **C1 的坍塌检查**：没有脚本检查“12 层/8 层输出无恒零”；没有 per-dim std/NaN/Inf 的固定协议。
3. **C2 的盲看 sheet**：`_b0_quality_floor.py` 只算 R；没有生成 64 图/臂去标签盲看 sheet 的脚本/模板。
4. **C3 的 CFG/steps 选择**：没有脚本在 val（或 test）上扫描 `{1.0,1.5,2.5}` 并输出“同一最优值”。
5. **C3 的 CMMD/KID caption-grouped paired bootstrap**：没有实现；`eval_protocol_v2.py` 只有 image-level CMMD bootstrap，`eval_kid_clip.py` 无 CI。
6. **C3 的 G2 ①/② 与 CI**：没有 latent RMS S/G 比值的 bootstrap 脚本；`_b0_quality_floor.py` 只给每臂 R，不输出 S/G 比或 CI。
7. **最终归档汇总器**：没有脚本把 C1/C2/C3 映射为唯一 GO/GRAY/NO-GO 表（见 M13）。

> **A 面结论：L1/L3/L4/L5 可执行；L2/L6 可执行但文案/定位需修订；L7、C1、C2、C3 均需补脚本或补口径。**

---

## 2. B. 科学有效性（重点审计）

### 2.1 S 臂 vs G 臂不是严格“只差集合结构”一个变量

**(a) 参数量/结构差异。** `SetGenBackbone` 相比 `DiTBackbone` 多了：

- `dmu` 128 参数（64×2）、`log_sigma` 128、`bias_raw` 1；
- `FourierMuEmbed` 两层 MLP：32→width→width（w560 时 332,640 参数）；
- 少了 DiT 的 `pos` 参数 64×560=35,840。

净差 w560 为 **+297,057 参数**（84,768,641 vs 84,471,584，+0.352%，smoke.json L3b）。虽然落在 ±2% 内，但“参数量相同”应写成“±2% 内匹配”，并披露这个差值；它来自位置编码实现，不是完全相同的参数预算。

**(b) 更严重：初始化与数据顺序没有对齐。** `train_v2_fast.py:191` 的 `set_seed(args.seed)` 发生在 `:256` 建模之前；模型构建消耗的 RNG 因 arm 不同而不同：

- DiT：`in_proj` → `pos=randn` → `text_proj` → `t_embed` → blocks；
- SetGen：`in_proj` → `dmu`（zeros，不耗 RNG）→ `log_sigma`（full，不耗 RNG）→ `bias_raw`（zeros，不耗）→ `Fourier` 的两层 Linear → `text_proj` → `t_embed` → blocks。

本次审计只读实测（`set_seed(0)` 后分别 `build_arm('dit')` / `build_arm('setgen')`）：

- `in_proj.weight` 相同；
- **`text_proj.weight` 不相同**；
- **`blocks[0].self_attn.qkv.weight` 不相同**；
- 随后 `torch.randint(0, 12000, (32,))` 的第一个 batch 索引分别为 `[7433,8385,4475,4172,...]` vs `[11131,3537,7657,1961,...]`。

也就是说，`train_v2_fast.py:398-408` 的数据 batch、`torch.randn_like` 的噪声、`torch.rand` 的 t、以及 `text_dropout` 的整 batch 丢弃，**在两臂之间不是同一序列**。因此“同 seed”只保证同一 arm 内可复现，不保证 S/G 共享数据与噪声。这是比参数量更实质的混杂：C1 的 Δ_val 可能来自不同的数据顺序/初始化，而非集合结构。

**建议冻结口径（M1）**：
> “两臂共用 `--init_seed` 与独立的 `--data_seed`。正式训练前由 `scripts/_setgen_fairness.py` 验证：(i) 两臂共享参数（`in_proj`、`text_proj`、`t_embed`、所有 `blocks.*`、`norm_out`、`ada_out`、`out`）在初始化时逐元素相同（或从同一 DiT 初始化拷贝）；(ii) 前 100 个训练 batch 的索引、z0、t、text_dropout mask 完全一致（SHA256 相同）。不满足则不得把 Δ_val 解释为集合结构差异。”

如果不想改代码，**至少把 C1 改为 3 seeds**，并把“同 seed”改写为“每臂各用 seed 0/1/2，seed 控制该臂自身的初始化与数据顺序；跨臂差异按 seed 均值报告”，同时承认初始化不同是额外的随机因素。

**(c) “集合结构”语义。** `SetGenBackbone` 的 μ 是 `nn.Parameter` 的**全局 per-slot 坐标**（`dmu`，`set_gen.py:118`），不是由内容 token 预测的 per-sample 几何；`SetGenBlock` 仍按槽位顺序处理 token。L4 的“联合置换 (x, μ, σ)”是任何带 per-slot 参数的 slot-wise 模型都能满足的性质（把 μ/σ 一起置换即可），**不能证明真正的无序集合生成**。docs/51 §8.2 已诚实写了“不是完整的生成 μ/σ 的变长函数基元集合”，但 §0 目标、§3.1 标题和 §3.2“唯一区别=集合结构”仍容易让读者把它当成“set-to-set”。**建议在 v1.1 中统一改称“连续坐标位置编码 + 几何 attention bias 的 slot-wise 生成器（S） vs learned per-slot PE 的 DiT（G）”，并把“集合式”主张限制在 §8.2 的限定句内，或把 μ/σ 改为从 token 内容预测的 per-sample 量（那是另一个实现与另一个预注册）。**

### 2.2 C1 的 Δ_val ≤ +0.005 非劣判据

- **点估计本身有可解释性**：flow loss MSE 约 1.0 量级，0.005 约 0.5%，与 docs/47/48 中 π vs DiT 的 0.0003–0.03 差值量级相近，作为“非劣界”不算荒谬。
- **但单 seed 不可识别**：docs/48 §2.2 实测 20k 三个 seed 的 `SD_max = 0.006105`；0.005 只有 **0.82×SD**。在 1 seed 下设 PASS/GRAY 边界，等于让初始化/数据顺序噪声决定归档。若两臂初始化/数据顺序还不一致（M1），问题更严重。
- **建议冻结口径（M4）**：C1 直接从 **2 seeds（seed 0/1，两臂各 2 个 20k run）** 开始；`Δ_seed = val_flow_loss(S,seed,best) − val_flow_loss(G,seed,best)`（val[256:768]，逐图配对）；报两个 seed 与均值。PASS = `mean(Δ) ≤ +0.005` 且 `max(Δ_seed) ≤ +0.020` 且两臂均无坍塌；GRAY = `mean(Δ) ≤ +0.020` 且无坍塌但未达 PASS；FAIL = 其余。若预算只允许 1 seed，则必须把非劣界改为 `+0.020` 并明确“单 seed 描述性”，不能声称 0.005 非劣。

### 2.3 C2 的 B0 口径

- **R 的公式**：`_b0_quality_floor.py:40-57` 实际是“同 caption 内 4 seed 两两 RMS 的合并中位数”除以“同 seed 跨 caption 两两 RMS 的合并中位数”。docs/47:177-181 的“先按 caption 求跨 caption 平均、再除以同 caption 4-seed 平均、最后对 caption 取中位”是另一种估计量；两者在 B0 报告里分别给出 0.1240 与 0.1255（π）——差 1.2%，不影响 B0 FAIL，但**冻结时必须二选一**。
- **盲看**：docs/51:48 的 4 caption × 16 seed = 64 图无法从 32 caption ×4 seed 的 128 图中得到；应写成“从 128 图中固定取 16 caption ×4 seed = 64 图/臂（按 `eval_caps_v2.json` 前 16 条 caption、seeds 0–3），去标签随机排列”。
- **R 的零分母**：`same_stats['median']==0` 时 `_b0_quality_floor.py:57` 返回 `ERROR`；docs/51 的规则没有 ERROR 归档。应定义“同 caption RMS 中位数 <1e-6 视为坍塌，C2=FAIL”。
- **per-arm 口径**：C2 的 128 图/臂说明 R 应分别算 R_S、R_G；但 docs/51 只写一个 R。需要明确 C2 PASS = `R_S≥0.50 且 R_G≥0.50`，且两臂盲看均 ≥50%；任一 R<0.30 或任一臂盲看 >50% 不可辨认 → C2 FAIL；其余（含至少一臂 0.30≤R<0.50）→ GRAY。

**建议冻结口径（M7）**：直接把上述“以 `_b0_quality_floor.py` 为准的公式 + per-arm + ERROR→FAIL + 64 图抽取规则”写进 §0.3 C2 与 §5.2，并给 `--pi-dir`/`--dit-dir` 命令。若保留 docs/47 的 per-caption 公式，则必须修改脚本并重新跑 B0 对照，不能两套并存。

### 2.4 C3 的 CMMD/KID 比值 CI 与“优势轴”

- **参考集与 caption 不匹配（最严重）**：C3 生成 32 caption ×16 seed=512 图；参考集为 val[256:768] 512 张不同 prompt 的原图。`eval_caps_v2.json` 的 32 条 caption 只有 11 条落在 val[256:768]（其余 6 条在 val[:256]、15 条在 val[768:1500]）。即使 S/G 完全一样，CMMD/KID 也会被“32 个重复 caption vs 512 个不同 caption”的覆盖差异主导。**这是 C3 不可解释的主因，不是模型差异。**
- **CMMD/KID 的比值**：`eval_protocol_v2.py:48-66` 的 `rbf_mmd` 返回无偏 MMD²（可为负），`eval_kid_clip.py:64-73` 的 KID-CLIP 也是无偏多项式核 MMD（可为负）；两者相除的比值在分母接近 0 或为负时无定义。必须改为有偏（非负）MMD²，或定义“若分母 <1e-8/为负则用绝对差值 δ 判据”。同时 CMMD 是 MMD²，不是距离；`CMMD_S ≤1.10×CMMD_G` 的含义是平方量比，应写清。
- **KID 的地位**：docs/43 F3（line 419-424）明确“KID 仅附录，n≥512 + CI”；docs/51:60 把 KID 与 CMMD 并列为 G1 双门，和路线图不一致。建议 G1 主判据只用 CMMD，KID-CLIP 作为附录的 CI 报告；若 Lead 坚持双门，应写明“本协议是对 docs/43 F3 的显式覆盖”，并做多重指标校正。
- **G2 优势轴**：`R_S/R_G ≥1.10` 的 R 分母是 same-caption seed RMS；一个模型如果**同 seed 多样性更低**，R 会更高，反而可能通过 G2②，这与 G2①“seed RMS 越大越好”自相矛盾。建议 G2② 加守卫：`same-caption seed RMS_S ≥0.90×same-caption seed RMS_G`（或改用绝对 cross-caption RMS 比值），并对 G2①/② 都做按 caption 的 bootstrap 95% CI；两个轴用 Holm 校正，不能只挑一个通过。
- **G2 的统计单位**：32 个 caption 只有 32 个 cluster，CI 可能很宽；建议 C3 的分布集用 512 个 caption（1 图/条）增加 cluster 数，G2 用 C2 的 32×4 集单独报告。

### 2.5 参数匹配与训练配方

- L3b 的 0.35% 参数差本身可接受，但需在 docs/51 §3.4 表中明确写出两臂的实测参数量（84.47M vs 84.77M），而不是只说“≤±2%”。
- `docs/51:145` 的“warmup 500”在 `scripts/train_v2_fast.py` 中不存在：`train_v2_fast.py:272` 只有 `CosineAnnealingLR(opt, T_max=args.steps)`，全仓库无 warmup 实现（仅 `train_c2_tokenizer.py`、`train_patch_ae_256.py` 有）。这是训练配方与代码的直接不一致（M6）。
- `docs/51:149` 说“保存 raw `model_best.pt`”，但 `train_v2_fast.py:139` 帮助文本和 `:366-375` 都说明 `model_best.pt` 是 **EMA 权重**（先 `ema.copy_to(model)` 再 save）。必须统一为“EMA best”或新增 raw best 开关（M6）。
- `docs/51:149` 说监控 `val[:256]`，但 `train_v2_fast.py:219-228` 只用 `sp['val']` 全量 1500；需要派生 split 或新增 `--val_limit 256`（M6）。
- `docs/51:150` 的 seed 0 与 `train_v2_fast.py:191` 的全局 seed 混用；M1 已说明。

### 2.6 结论

**B 面结论：需修订。** 不是“方向错”，而是当前协议不能保证 C1/C2/C3 测的是“集合结构 vs 网格 DiT”这一个变量：初始化/数据顺序、C1 的监控集/单 seed、C3 的 caption/参考集和指标实现都会引入更强的替代解释。

---

## 3. C. 与 docs/43 §11 / docs/50 §9 的一致性

| 检查点 | 判定 | 证据/说明 |
|---|---|---|
| 是否误启动 C3 Gaussian 生成器 | **PASS（未启动）** | docs/51 §0.4、§1.2 明确“不写 C3 Gaussian 生成器/不做 D2/D3”；F1 的 S 只是 VAE 特征上的对照实现；与 docs/50 §9 第1条“不写 C3 集合式生成器”一致 |
| 是否误启动 D2/D3 | **PASS（未启动）** | docs/51 §1.2 明确不做 π 组合；没有训练 g_c/算子求交 |
| 是否夸大“函数基元表征”主张 | **部分不一致，需修订** | docs/51 §1.4、§8.2 已明确“F1 只测生成器，不测表征”；但 **§8.1 写“后者已被 C2 NO-GO 否定”**，docs/49 §5 的诚实边界是“C2 失败只能说明当前这版 Gaussian tokenizer + 该预算打不过 patch AE，不能证明函数基元路线原则上不可能”（docs/49:132）；docs/50 §9 第4条也只是“低 token 预算 Gaussian tokenizer 不优于 patch AE”的方法学负结果，不是 F1 的负结果。见 M16。 |
| 是否把 NO-GO 分支写成不存在的结论 | **PASS（这是预注册，不是结果文档）** | docs/51 §0.1 说明只执行 Phase L；§7 状态“待回填”；没有把 Phase C 的结果写成已发生。但建议把内部第三阶段改名，避免与 docs/43 的 C3 混淆（N2）。 |
| C3 的名义冲突 | **需注意** | docs/51 §0.3 的“C3 · 正式生成对照”与 docs/43/docs/50 的“C3 Gaussian 生成器”同名但不同物；§0.4 已解释，但归档时容易混。建议改名 `G 阶段（生成对照）` 或 `C3'`. |
| 与 docs/43 §11 整体路线 | **基本一致** | docs/43:466 “C2 重建不达标 → 退回 VAE 特征 + 集合生成器”；docs/51 §0/§1 对应；没有把 F1 写成“π 架构成功”。 |
| 与 docs/43 F3 指标 | **不一致** | docs/43:423 把 KID 列为附录、仅 n≥512+CI；docs/51:60 把 KID 作为 G1 双门。见 M11。 |

---

## 4. D. 本地门与实测一致性

### 4.1 L2：27.0 dB 阈值 vs 实测 val512 27.447

- `vae_ref_512.md` line 7–12：正式集 512 张 **27.4470 dB**，SE 0.1841；val[:256] 27.5933；val64 27.7465（与 docs/50 的 27.7464 精确复现）。**27.0 的阈值比实测均值低 0.447 dB ≈2.4×SE**，作为“decode 链路完整性”门是合理的保守下限。
- 但 docs/51:25 写“预期 ≈27.7”是把 **val64 的 27.746** 当成了 val512 的期望；v1.1 应改为“val512 实测 27.447±0.184，阈值 27.0 为其 ~2.4 SE 下方；val64 参考 27.746”。这是事实性修正，不是判据改变（N1）。
- 另：docs/51 §2 line 94 把 27.72 写成“参考上限”；docs/49 S6 已指出这是“参考基线”，不是上限（生成器可超过 VAE）。建议统一改为“参考基线（VAE recon，不是上限）”。

### 4.2 L3–L6 smoke 是否真的覆盖判据

- **L3（参数量/前反向）**：覆盖；`smoke.json` 三组参数量差 0.35–0.78% 全 PASS；forward/backward shape/finite 全 PASS。
- **L4（置换）**：覆盖字面判据；max diff 2.38e-7。但仅测联合置换，不能证明“集合结构”（见 M2）。
- **L5（几何健康）**：覆盖 init 范围/对称/对角/σ/bias_scale；全部 PASS。注意 σ 公式与代码不一致（M17）。
- **L6（过拟合）**：覆盖“末50<首10×0.5”；`ratio=0.3745` PASS。但它是 8 图/300 步/w128/d4 的**接线 smoke**，不覆盖：① w560/d12 在正式 batch 下的优化稳定性；② 文本路径是否真的被使用（loss 下降可以来自无条件先验）；③ μ/σ/Fourier 是否获得有效梯度。实际 `runs/setgen_prep/pilot/{setgen_pilot,dit_pilot}` 的 val 曲线为 `2.0019→1.9975`（300 步几乎不动），说明“train loss 下降”不等于 val/生成有改善。建议把 pilot 标为“仅接线”，并加一项 w560/d12 的 500–1000 步正式配置 pilot（N5）。
- **300 步 8 图过拟合是否足以称 smoke**：**足以称“优化/接线 smoke”，不足以称“模型可用”**。如果 docs/51 §7 的 pilot 只要求“loss 下降/无 OOM”，现在的 pilot 满足 train loss 下降（2.008→1.563），但 val 基本不动；必须明确它不进入任何正式表（docs/51 §7 已有“不得冒充正式结果”，但 v1.1 应给 pilot 一个 `non_formal: true` 的 manifest）。

### 4.3 L7 预算外推（4060×4–5 估 4090）

- `bench_local.json` 的 w560/d12 **只测 batch4**（因为 4060 8GB），且 `_setgen_bench.py:59-69` 不含 `optimizer.step()`、不含 EMA、不含数据加载；`peak_mem_mb` 729/734 MB 只是模型+激活，不是正式训练的峰值。
- `est_20k_hours_4090_x4_same_batch`/`x5` 是脚本用同一个 median 直接除以 4/5（`_setgen_bench.py:101-103`），**没有任何 4090 实测或架构依据**；`docs/51:30` 的“按 4090≈4–5× 4060 外推”只是假设。
- 用已有实测校准：`runs/_qwen15k/a30_dit_ref/train_console.log` 显示 30k DiT 训练 2,877s（10.43 it/s，0.80h）、`runs/_qwen15k/a30_p1_o1_g0/train_console.log` 显示 30k π w560 训练 3,885s（7.72 it/s，1.08h）→ 20k 约 **0.53–0.72h/臂（4060）**。这说明 L7 的“≤1.0h/20k/臂”在 4060 上都可能通过，不需要 4–5× 的 4090 外推；但**正式 batch32+optimizer 的 4060 峰值很可能超过 8GB**，所以必须明确正式配置是 4090/5090，L7 只是“算力上界 sanity”，不是“4090 实测”。
- docs/51 §6 的预算表和 `bench_local.json` 的 0.071h 相差约 8–10 倍（0.071 vs 0.6–0.8h/臂），读者无法知道哪个是正式预算；见 M14。建议 v1.1 统一成一张表：`4060 实测（b32/含 optimizer, 若 OOM 则 b16）` → `4090 估算（用 4–5× 仅作保守上界，并标注假设）` → `GPU·h`；或直接以 docs/48 的 30k 实测 1.08h 校准为 `π 20k≈0.72h（4060）`，再给出 4090 的区间。

### 4.4 本地准备状态

- `docs/51 §7` 的状态列全部是“待回填”，但实际产物已存在：`vae_ref_512.md`、`latent_audit.json`、`smoke.json`、`bench_local.json`、`pilot/`。v1.1 冻结前必须回填 PASS 值、路径、生成时间、SHA256，否则冻结清单与协议状态不一致（M15）。
- `pilot/` 实际是 `width=128/depth=4`、**全量 12k 数据**、300 步、val 1500（不是 docs/51 §7 所写的“8–32 图小规模”）；这是个文档与产物不一致，v1.1 要么改产物口径（重新跑 8–32 图 pilot），要么改文字并标注 pilot 用的是全量数据的子采样 batch（当前 args `limit=0`）。见 N5。

---

## 5. E. 冻结清单/复现路径

### 5.1 当前 git 状态（2026-11-15 12:44）

`git status --short` 显示以下关键文件**全部 untracked**：

- `?? docs/51_NO-GO分支_F1_VAE特征集合生成器_预注册.md`
- `?? pi/models/set_gen.py`
- `?? scripts/_setgen_smoke.py`
- `?? scripts/_setgen_bench.py`
- `?? scripts/audit_vae_fallback.py`
- `?? runs/setgen_prep/`（全部 smoke/bench/pilot/data）
- `?? runs/c2_go_no_go/`（images_256.npy 等依赖）

当前 HEAD 为 `9b518079b5d63d1fde03e355fe256b05b5e9b90d`，只是 docs/50 的提交，**不包含本协议、setgen 代码或本地准备产物**。docs/51 §7 的“提交 git + 写 SHA256”目前一项也未完成；如果按现状冻结，协议/代码/结果三者在 git 中没有可核验的对应关系。

### 5.2 §7 清单缺项

docs/51 §7 的哈希清单只列了：

`docs/51 v1.1`、`pi/models/set_gen.py`、`pi/models/arms_v2.py`、`scripts/train_v2_fast.py`、`scripts/_setgen_smoke.py`、`scripts/audit_vae_fallback.py`、`latents.npy/manifest.json/split_v2.json/images_256.npy`。

缺少（但这些都会影响正式结果）：

- `scripts/_setgen_bench.py`（L7 证据）
- `scripts/_b0_quality_floor.py`（C2 的 R）
- `scripts/sample_v3.py`（C2/C3 采样）
- `scripts/eval_protocol_v2.py`、`scripts/eval_kid_clip.py`（C3 指标）
- `pi/models/dit.py`（`TimestepEmbedder`/`modulate`）、`pi/train/losses_v2.py`、`pi/models/latent_patch.py`、`pi/utils/common.py`（EMA）
- `runs/real/qwen15k/text_emb.npz`（1.8GB，训练文本条件）、`runs/real/qwen15k/eval_caps_v2.json`（C2/C3 的 32 captions）
- VAE 权重文件 `D:\ComfyUI-aki-v1.4\ComfyUI-aki-v1.4\models\vae\vae-ft-mse-840000-ema-pruned.safetensors`（L2/C3 解码）
- `runs/c2_go_no_go/images_256.npy`（参考图；清单写了文件名但没写路径）
- `scripts/_setgen_bench.py`/`scripts/_b0_quality_floor.py`/`scripts/sample_v3.py` 的版本

另外 docs/51 §7 只说“服务器 SKU 与开始时间”，没有固定 **GPU 型号/TGP/driver/CUDA/torch/bf16/实例 ID**，也没有 `formal_start_utc` 的格式与时区。C2/C3 的采样设备/VAE 版本也要记录。

### 5.3 pilot/smoke 与正式表隔离

docs/51 §7 有“未冻结前任何 run 只能标 pilot/smoke，不进入正式表”，但没有可执行的标签机制：

- `runs/setgen_prep/pilot/{setgen_pilot,dit_pilot}/model.pt` 的 `args` 是 `width=128,depth=4,batch=8,steps=300,limit=0`（全量 12k 训练数据），不是 §7 描述的“8–32 图”；
- `runs/setgen_prep/smoke/train_smoke_*`、`lead_synth_*` 也未被 manifest 标记；
- 没有 `runs/f1_setgen/` 目录或 `freeze_manifest.json`（Phase C 前才生成，但 v1.1 应规定 schema）。

**建议冻结口径（M15）**：在 v1.1 §7 加一个固定 schema，见下。

---

## 6. Must-fix 表（M1–M17）

> 说明：以下每条都按“可直接抄进 docs/51 v1.1”的方式写建议；编号顺序即建议修复优先级。所有证据行号均指 docs/51 v1.0 或代码文件当前状态。

| 编号 | 问题 | 证据（文件:行/实测值） | 建议的冻结口径（可直接抄进 docs/51 v1.1） |
|---|---|---|---|
| **M1（最高优先）** | S/G 不是严格单变量：初始化、数据顺序、噪声、text-dropout mask 不一致 | `train_v2_fast.py:191` `set_seed` 在 `:256` 建模前；`set_gen.py:114-129` 构造 dmu/log_sigma/bias/Fourier；`arms_v2.py:201` DiT pos；本次只读实测 `set_seed(0)` 后 DiT/SetGen 的 `text_proj.weight`、`blocks[0].self_attn.qkv.weight` 均不相等，首个 batch 索引分别 `[7433,8385,...]` vs `[11131,3537,...]`；`train_v2_fast.py:398-408` 用全局 RNG 取 batch/z0/t/text_dropout | “两臂共用 `--init_seed`；共享模块（`in_proj`、`text_proj`、`t_embed`、`blocks.*`、`norm_out`、`ada_out`、`out`）从同一 DiT 初始化或逐元素相同；数据/噪声使用独立的 `--data_seed` Generator，前 100 个 batch 的 indices/z0/t/dropout mask 两臂逐元素一致（SHA256 相同）。正式训练前运行 `scripts/_setgen_fairness.py` 检查并写入 `runs/f1_setgen/freeze_manifest.json`。不满足则该 run 不得进入 C1。” |
| **M2** | “集合结构”语义过强；L4 的联合置换是 slot-wise 模型都满足的弱性质，不能证明无序集合生成 | `set_gen.py:118` `dmu` 是全局 per-slot 参数；`set_gen.py:136-142` μ/σ 由参数直接得到；`set_gen.py:192-199` 按槽位顺序处理；`docs/51:27` L4 只测联合置换；`docs/51:97/198` 已承认“不是完整集合” | “S 臂的准确定义是‘每槽位可学习连续坐标 + Fourier 坐标嵌入 + 几何 attention bias 的 slot-wise 生成器’；它不检验真正的无序集合/变长基元生成（见 §8.2）。L4 只作为实现正确性检查，不作为‘集合结构有效’的证据。若下一阶段要检验真正的 set-to-set，必须另立预注册并把 μ/σ 改为由 token 内容预测的 per-sample 量。” |
| **M3** | C1 正式测量仍用训练监控集 `val[:256]`，且没有独立 `eval_val_flow` 脚本；val_batch/seed 未固定 | `docs/51:38` 明写 `val[:256]`；`docs/51:90/149` 训练监控也是 `val[:256]`；`train_v2_fast.py:219-228` 直接用 `sp['val']` 全量 1500，无 `--val_limit/--val_offset`；`:335-358` `eval_val_raw` 只在训练内、无 per-image 输出；`:340-347` 固定 seed 20240101 但 `torch.rand` 序列随 `val_batch` 变 | “训练监控固定 `val[0:256]`；C1 正式评测固定 `val[256:768]`（512 张），使用独立 `scripts/eval_val_flow.py`：`--ckpt <model_best.pt> --split_json runs/real/qwen15k/split_v2.json --val_offset 256 --val_limit 512 --val_batch 32 --seed 20240101`，输出逐图 flow loss、均值、paired bootstrap 95% CI；两臂用同一命令、同 batch/seed。不得用 `val[:256]` 做 C1 判决。” |
| **M4** | C1 单 seed + 0.005 非劣界 < 已实测 seed 噪声（0.0061），无法区分模型差异与随机初始化 | docs/48 §2.2：20k 三 seed `SD_max=0.006105`；docs/51:150/201 单 seed 为主；0.005/0.0061=0.82 SD；M1 还引入初始化/数据顺序差异 | “C1 预注册 2 seeds（seed 0/1，两臂各 2 个 20k run）。`Δ_seed = Δ_val(seed)` 均按 val[256:768] 逐图 paired 计算。PASS = `mean(Δ) ≤ +0.005` 且 `max(Δ_seed) ≤ +0.020` 且两臂无坍塌；GRAY = `mean(Δ) ≤ +0.020` 且无坍塌；FAIL = 其余。若预算只够 1 seed，必须把非劣界改为 +0.020 并在结果中标注‘单 seed 描述性、不能声称 0.005 非劣’。” |
| **M5** | C1 的坍塌判据（“12层/8层输出无恒零”）和 20k→30k 扩展阈值（0.15/1k）不可执行；0.15/1k 与实测尾部 0.021/1k 相差 7×，规则永远不触发 | docs/51:39 “12层/8层输出无恒零、无 loss 锁死 2.0”无定义；docs/51:42 “每点降幅 >0.15/1k 的 20k 口径”；docs/48 §2.2 20k 尾部每 1k 增量约 −0.021/−0.022；全仓库无坍塌检查脚本 | “坍塌定义（固定）：20 个 val 点的 val_loss 全部 finite；最后 3 个 val 点（18k/19k/20k）均 <1.95（v≡0 时 E‖z1−z0‖²≈2.0）；在固定 val batch（seed 20240101）上，v 的每维 std 的 5% 分位 >1e-4；任一不满足 = 坍塌。扩展规则：仅当两臂 best_step=20k 且 18k/19k/20k 的逐点降幅均 >0.015（与 docs/48 尾部 0.021 同量级）时，两臂从 0 重训 30k cosine（不可续训）；否则不扩展。报告写 `runs/f1_setgen/c1_curve.json`。” |
| **M6** | 训练配方与 `scripts/train_v2_fast.py` 不一致：无 warmup；`model_best.pt` 实际是 EMA；监控 val 不能用 `val[:256]`；`--val_every` 默认 2000 vs 协议 1k；`--val_batch` 未固定 | `train_v2_fast.py:272` 只有 `CosineAnnealingLR`，无 warmup（全仓库无 warmup）；`:139` 帮助和 `:366-375` 为 EMA best；`:219-228` 整个 val；`:136` val_every 默认 2000；`:137` val_batch 默认 64 | “二选一后冻结：(A) 在 `train_v2_fast.py` 增加 `--warmup 500`（Warmup+Cosine），`model_best.pt` 明确为 EMA(0.999)/每10步权重，训练监控用 `runs/real/qwen15k/split_f1_monitor.json`（val=前256）且 `--val_every 1000 --val_batch 32`；(B) 若保留当前脚本，则 docs/51 §4 改为‘无 warmup，cosine 从 step1 开始；model_best.pt 为 EMA 权重；val 监控全量 val 1500’，并把 C1 正式测量仍按 M3 独立脚本。两臂命令必须逐字相同，仅 `--arm` 不同。” |
| **M7** | C2 的 R 公式、盲看 64 图、per-arm 归档、ERROR 分支均不闭合；“4 caption×16 seed”与 32×4 的 128 图矛盾 | docs/51:46-51；`_b0_quality_floor.py:40-57` 实际公式（same=同 caption 所有 4-seed 两两、cross=同 seed 跨 caption 两两，合并中位数）；docs/47:177-181 是另一种“按 caption 平均”公式；docs/51:48 4×16=64 但 C2 只生成 32×4=128；`_b0_quality_floor.py:57` 零分母返回 ERROR | “C2 一律以 `_b0_quality_floor.py` 为准：`R = median(同 seed 下 32 caption 两两 latent RMS) / median(同 caption 内 4 seed 两两 latent RMS)`；`R_S`、`R_G` 分别计算。PASS = `R_S≥0.50 且 R_G≥0.50` 且两臂盲看均 ≥50% 可辨认；GRAY = 至少一臂 0.30≤R<0.50 且两臂无 FAIL；FAIL = 任一 R<0.30 或任一臂盲看 >50% 不可辨认；`same-caption median <1e-6` 或 `ERROR` = FAIL。盲看从 128 图中固定取 `eval_caps_v2.json` 前 16 条 caption × seeds 0–3 = 64 图/臂，去标签固定 seed 洗牌，记录 reviewer/score。” |
| **M8** | C3 生成 32 caption×16 seed 与参考集 val[256:768] 512 张不同 caption 不匹配；32 条 `eval_caps_v2` 只有 11 条在正式参考集 | `docs/51:58` 32×16 与 `val[256:768]` 512；`runs/real/qwen15k/eval_caps_v2.json` 32 条；本次映射：在 `caps_v2` 的索引 `[1,569,...,14230]`，在 `split_v2['val']` 的位置 `[0,46,...,1426]`：**6 条 val[:256] / 11 条 val[256:768] / 15 条 val[768:1500]**；`docs/45:126` 说明 eval caps 是 `val_caps[::step][:32]` | “C3 分布集：`captions = [caps_v2[i] for i in split_v2['val'][256:768]]`（512 条，每条 1 图，seed0，40 步）；参考集 = `runs/c2_go_no_go/images_256.npy[split_v2['val'][256:768]]`（512 张原图；另报 VAE-decoded reference 作为敏感性）。优势轴 G2 使用 C2 的 `eval_caps_v2` 32 条 × seeds 0–3 ×40 步的 128 图/臂（不另生成 32×16）。若保留 32×16 设计，必须把参考集限定为这 32 条 caption 对应的 32 张 val 图，不能与 512 张混合。” |
| **M9** | C3 的“sampling steps/CFG 在 val 上先固定小网格 {1.0,1.5,2.5} 后取同一最优值”不可执行：只给了 CFG 值、没给步数；在 val 上选又用同一 val 参考集评价，存在选择泄漏；无选择脚本 | docs/51:58；`sample_v3.py:142-148` 只有 `--steps/--cfg/--seeds`；全仓库无 CFG 选择脚本；`eval_protocol_v2.py:71-79` 无 CFG 选择参数 | “C3 采样步数固定 40（与 C2 相同）。CFG 网格固定 `{1.0,1.5,2.5}`；在 **test[:32] 的 32 条 caption × seeds 0–3 ×40 步**（与 val 正式集不重叠）上，两臂共用同一选择分数 `mean CLIP-score`（或对 test 参考的 CMMD），取一个对两臂相同的 CFG；记录选择 JSON 与命令。正式 C3 只用该 CFG，禁止在 val[256:768] 上重选。” |
| **M10** | C3 指标实现不存在/路径错误：`pi/eval/metrics.py` 是 3D Shapes 因子度量，不是图像 CMMD/KID；`eval_protocol_v2.py` 只有 CMMD 且 bootstrap 是 image-level；`eval_kid_clip.py` 只有 KID-CLIP、无 CI、默认全 val | `pi/eval/metrics.py:1-43`、`:450-...` 是 3D Shapes；`eval_protocol_v2.py:72-74` 默认 guofeng 路径、`:130-142` 只 CMMD、image-level bootstrap；`eval_kid_clip.py:64-73` 多项式 KID-CLIP、`:81` 全 val、无 bootstrap；docs/51:159 却写“用 pi/eval/metrics.py 与 eval_kid_clip.py” | “新增并冻结 `scripts/eval_f1_generator.py`：输入 `--gen setgen=... --gen dit=... --ref_latents runs/real/qwen15k/latents.npy --ref_manifest ... --split_v2 ... --ref_offset 256 --ref_limit 512 --n_boot 1000 --out ...`；CMMD 使用 L2 归一化 CLIP-L 图像特征的 RBF-kernel **有偏 MMD²**（σ=固定参考集中位距离），KID-CLIP 使用 degree-3 多项式核有偏 MMD²；按 caption 分组 paired bootstrap（同一 caption 重采样同时用于两臂，reference 固定；另报 reference-resampled 敏感性）；输出 JSON schema 固定。`pi/eval/metrics.py` 不参与 C3。” |
| **M11** | C3 的 G1 把 KID 与 CMMD 并列为双门，和 docs/43 F3“KID 仅附录”冲突；无偏 MMD² 可为负，比值判据在分母接近 0 时无定义 | docs/43:419-424（KID 仅附录、n≥512+CI）；docs/51:60 双门；`eval_protocol_v2.py:48-66` 的 `rbf_mmd` 是无偏 MMD²（可为负）；`eval_kid_clip.py:64-73` 也是无偏多项式 MMD（可为负） | “G1 主判据为 **CMMD**：`r = CMMD_S / CMMD_G`，要求 95% CI 上界 ≤1.10；CMMD 使用**有偏（非负）** RBF MMD²，若 `CMMD_G < 1e-8` 则改用预注册的绝对非劣界 `CMMD_S − CMMD_G ≤ δ`（δ 在 v1.1 固定）。KID-CLIP 作为附录：报点估计与 95% CI，不作为 G1 门；若 Lead 坚持双门，需写明这是对 docs/43 F3 的显式覆盖，并对两指标做 Holm 校正。” |
| **M12** | G2“优势轴”可被低 seed 多样性通过：`R_S/R_G ≥1.10` 的 R 分母是同 caption seed RMS，若 S 的 seed 多样性更低，R 反而更高；G2①（seed RMS 大）与 G2② 方向可互相矛盾；且 G2 无 CI/多重比较 | docs/51:61；`_b0_quality_floor.py:40-56` R 定义；`eval_protocol_v2.py:153-167` 的 diversity 是 CLIP 空间，不是 latent RMS | “G2①：C2 的 128 图/臂（32 caption×4 seed）上，`median same-caption seed latent RMS` 的 `S/G ≥1.10`，按 caption bootstrap 95% CI 排除 1.0；G2②：`R_S/R_G ≥1.10` 且 `same-caption seed RMS_S ≥0.90×same-caption seed RMS_G`（防止用 seed 坍塌换 R），按 caption bootstrap 95% CI 排除 1.0。G2 两个轴用 Holm 校正（α=0.05，单侧）；只报告一个轴通过时不得称‘双优势’。” |
| **M13** | 总体归档矩阵与 STOP 定义缺失：C1 GRAY 后仍可执行 C3 并可能 GO；C2 GRAY 的最终状态未定义；§0.4 的 STOP 无定义 | docs/51:67 “STOP→FAIL→GRAY→PASS”但全篇无 STOP 定义；docs/51:18/44/56 允许 C1 GRAY→C2→C3；C3 GO 只看 G1/G2，未引用 C1；C2 GRAY 只说“辅助” | “固定总归档矩阵：`STOP` 定义 = 任一臂 NaN/Inf、val loss 锁死 ≥1.95、正式配置 OOM 无法恢复、或预算 >1.5×；`C1 FAIL → F1-NO-GO(val)`；`C2 FAIL → F1-NO-GO(generation)`；`C2 GRAY → F1-GRAY(descriptive only)`；`C1 PASS + C2 PASS + C3 GO → F1-GO`；`C1 GRAY + C2 PASS + C3 GO → F1-CONDITIONAL-GO（只允许写下一阶段预注册，标题必须标 val 未达非劣）`；其余 C3 NO-GO → F1-NO-GO。每个 run 的结果表必须写一列 `verdict`，由 `scripts/f1_verdict.py` 从 JSON 唯一生成。” |
| **M14** | L7 未测正式配置（b32/optimizer/EMA），4090 的 4–5× 无依据；§6 预算表与 bench_local 的 0.071h 相差约 8–10 倍；C1 20k+30k 与 S0 的预算合计不自洽 | `_setgen_bench.py:59-69` 无 optimizer.step；`:101-103` `÷4/÷5` 为乘法假设；`bench_local.json` w560 d12 b4 dit 49.17ms/setgen 51.40ms、peak 729/734MB；est_20k_4090_x4 0.068/0.071h；docs/51:169-173 0.6–0.8h/臂、合计 4–5 GPU·h；实测 30k 日志 `runs/_qwen15k/a30_dit_ref/train_console.log` 0.80h、`a30_p1_o1_g0/train_console.log` 1.08h（4060） | “L7 改为两段：(i) 本机 4060 用 `w560/d12/batch16`（若 OOM 则 b8）测 `forward+backward+optimizer.step+EMA` 的 20k 预计，报告实测 it/s 与峰值显存；(ii) 4090 正式前在服务器同一脚本实测 `w560/d12/batch32` 的 20k 时间；4–5× 仅作保守上界，必须标注‘非实测’。§6 的表拆成 `C1-20k`、`C1-30k（替换 20k，不叠加）`、`C2`、`C3`、`S0（可选，另计）`，给加法公式与总计；不得把 20k 与 30k 两行直接相加。” |
| **M15** | 冻结清单不完整、关键文件 untracked；pilot/smoke 无隔离 manifest；SHA256/git commit/服务器 SKU/start time 未落地 | `git status --short`：docs/51、`pi/models/set_gen.py`、`scripts/_setgen_smoke.py`、`scripts/_setgen_bench.py`、`scripts/audit_vae_fallback.py`、`runs/setgen_prep/`、`runs/c2_go_no_go/` 全部 `??`；HEAD `9b518` 不含这些；docs/51 §7 缺项见 §5.2；`runs/f1_setgen` 不存在；pilot args `width=128,depth=4,limit=0` 与 §7“8–32图”不符 | “Phase C 前必须：(1) `git add` docs/51 v1.1、全部 pi/scripts 依赖、`runs/setgen_prep/` 结果脚本并提交，记录 `git rev-parse HEAD`；(2) `freeze_manifest.json` schema 至少含 `protocol_sha256`、每个代码/脚本/数据的 `path+sha256+bytes`（含 `text_emb.npz`、`eval_caps_v2.json`、VAE checkpoint、`images_256.npy`）、`git_commit`、`git_status_clean`、`gpu_name/tgp/driver/cuda/torch/bf16`、`formal_start_utc`、`pilot_runs[]`（含 `non_formal:true`、命令、输出路径）、`smoke_runs[]`；(3) `runs/f1_setgen/freeze_manifest.json` 写入前不得跑正式 run；pilot/smoke 一律标 `non_formal`。” |
| **M16** | §8.1/§1.4 把 C2 NO-GO 写成“否定函数基元表征”，并把 F1 的负结果错误挂到 docs/50 §9 第4条 | docs/51:197 “后者已被 C2 NO-GO 否定”；docs/49:132 “C2 失败只能说明当前这版 Gaussian primitive tokenizer + 该训练预算打不过 patch AE，不能证明函数基元路线原则上不可能”；docs/50:149 第4条是“低 token 预算 Gaussian tokenizer 不优于 patch AE”的方法学负结果 | “改为：C2 已在本项目 4096 总维预算下判 NO-GO（docs/50），**这不构成对函数基元路线的原则性否定**（docs/49 §5）。F1 若 NO-GO，只记录‘在冻结 VAE 特征、固定 64 token 预算下，连续坐标/几何 attention 的 slot-wise 生成器不优于 learned-PE DiT’，与 docs/50 的 Gaussian tokenizer 负结果分开归档；不得写成‘函数基元在真实图像上不成立’。” |
| **M17** | §3 规格与代码/参考配置不一致：(a) σ 公式代码用 `sigma.mean(dim=-1)` 的各向同性尺度，docs 写 `σ_i²+σ_j²` 且 σ=(N,2)；(b) docs 称 width560 “与 a30/dit 参考一致”，但 `a30_dit_ref` 实际 width=576 | `set_gen.py:174-176` `sig = sigma.mean(dim=-1); denom = sig_i²+sig_j²`；`set_gen.py:119` `log_sigma` shape (N,2)；docs/51:108-114；`runs/_qwen15k/a30_dit_ref/model.pt` args `width=576`，docs/48:77 也写 w576；a30 π 臂 w560；w560 params DiT 84,471,584 / SetGen 84,768,641 | “(a) 冻结为代码实际公式：`s_i = mean(σ_i[0], σ_i[1])`，`b_ij = −0.5·‖μ_i−μ_j‖²/(s_i²+s_j²)·bias_scale`；或改代码为逐轴 `Σ_axis (Δμ_axis²)/(σ_i,axis²+σ_j,axis²)` 后再冻结，二选一。(b) 改为‘主配置 width=560/depth=12/heads=8，与 a30 的 π 臂 width=560 一致；a30/dit 历史参考是 w576，本协议 G 臂按 560 重训，不与历史 DiT 参考同宽’；并列出两臂实测参数量表。” |

---

## 7. Nice-to-have（非阻塞）

| 编号 | 建议 |
|---|---|
| N1 | **L2 文案**：把 docs/51:25 的“预期≈27.7”改为“val512 实测 27.447±0.184（vae_ref_512.md）；27.0 为其 ~2.4 SE 下方；val64 参考 27.746”；§2 line94 的“参考上限”改为“参考基线（VAE recon，不是上限）”。判据本身不需要改。 |
| N2 | **改名**：把 docs/51 §0.3 的“C3 · 正式生成对照”改为“G 阶段（生成对照）”或“C3′”，避免与 docs/43/docs/50 的 C3 Gaussian 生成器混淆；§9 产物清单同步。 |
| N3 | **S0 预算**：docs/51 §3.3 的 S0（20k）没有出现在 §6 预算表；若要保留，明确“S0 为可选，不计入主预算；若跑，另加 0.6–0.8h/臂”，并给出 `setgen_nogeo` 的 smoke/bench。 |
| N4 | **Smoke 增强**：在 `_setgen_smoke.py` 增加：`dmu/log_sigma/bias_raw` 和 Fourier MLP 在真实 batch 上梯度非零；文本交换（correct vs shuffled vs null）loss 差值 >0（证明文本路径被使用）；`setgen_nogeo` forward 正常。L6 继续保留为接线 smoke，不升级为质量证据。 |
| N5 | **Pilot 定位**：为 `runs/setgen_prep/pilot/` 写 `pilot_manifest.json`（`non_formal:true`、args、产物、结论）；把 docs/51 §7 的“8–32 图”改为与实际一致，或重跑真正的 8–32 图 pilot；建议另做 `w560/d12` 500–1000 步 pilot 报告 train/val loss，作为“正式配置能启动”的证据（不作为质量门）。 |
| N6 | **C1/C2 的 CI**：C1 的 Δ_val 用 `eval_val_flow.py` 输出逐图 loss 后做 paired bootstrap（10k 次，按图重采样）；C2 的 R 用 caption bootstrap 1000 次报 95% CI；所有门先报区间再报点估计。 |
| N7 | **盲看脚本**：新增 `scripts/make_blind_sheet.py`：从 128 图/臂固定抽 16 caption×4 seed=64 图/臂，去标签、固定随机种子洗牌、输出 PNG + `blind_scores.csv`（reviewer、image_id、0/1、理由）；C2 的“可辨认”比例用 Wilson CI。 |
| N8 | **环境记录**：freeze manifest 增加 `nvidia-smi -q` 摘要（GPU 型号/TGP/driver/clocks.max.sm）、CUDA runtime、torch/diffusers/transformers 版本、实例 ID、每次 run 的 `start_utc/end_utc`。 |
| N9 | **命令块**：docs/51 §9 增加一段可直接复制的 Phase C 命令模板（train setgen/dit、eval_val_flow、sample_v3 C2/C3、eval_f1_generator），并把 `--seed 0` 与实际 `--init_seed/--data_seed` 对齐。 |
| N10 | **数据哈希**：`eval_caps_v2.json`（32 条）和 `caps_v2.json`（15000 条）都要进 freeze manifest；C3 若使用 512 条 caption，另建 `caps_c3_512.json` 并 hash，避免“32 条 eval caps”与“512 条参考 caption”混用。 |
| N11 | **视觉参考口径**：C3 的 CMMD/KID 主参考建议用 `images_256.npy` 原图；另报“VAE-decoded reference”（decode latents）作为敏感性，明确 VAE 重建 27.45 dB 对指标的影响。 |
| N12 | **术语**：`docs/51:135` 的“FR”改为“正式 run（formal run）”；`docs/51:39` 的“12层/8层”删除或定义具体 depth 配置。 |

---

## 8. 对 docs/51 v1.1 的逐节修改建议（§0–§9）

### §0 判定规则

1. **§0.2 L2**：更新 VAE 参考为 val512 `27.447±0.184`；阈值 27.0 注释“~2.4 SE 下方”；删除“预期≈27.7”。
2. **§0.2 L7**：改为“4060 实测需覆盖 optimizer.step+EMA；正式 batch 以服务器 4090/5090 实测为准；4–5× 仅作保守外推并标注假设”；把 `_setgen_bench.py` 输出和实际 L7 门对齐。
3. **§0.3 C1**：
   - 明确“监控 `val[:256]`，正式 C1 评测 `val[256:768]`（512 张）”，并新增 `scripts/eval_val_flow.py`（M3）；
   - 明确 2 seeds（seed 0/1）或把非劣界改为 +0.020 并声明单 seed 描述性（M4）；
   - 固定 collapse 操作定义和 30k 扩展阈值（M5）。
4. **§0.3 C2**：按 M7 写死 R 的脚本公式、R_S/R_G、盲看 64 图抽取、ERROR→FAIL；注明 `eval_caps_v2.json` 32 条。
5. **§0.3 C3**：按 M8 改 C3 分布集为 512 条 val[256:768] caption ×1 seed；G2 用 C2 的 32×4；按 M9 固定 steps=40、CFG 在 test[:32] 上选；按 M10/M11 固定 `eval_f1_generator.py` 与 CMMD 主门/KID 附录；按 M12 给 G2 加守卫和 CI。
6. **§0.4**：定义 STOP；给 M13 的唯一归档矩阵；将“C3”内部阶段改名（N2）。

### §1 范围边界

1. **§1.4**：删除“按 docs/50 §9 第4条”错误引用；改成 F1 自己的负结果定义（M16）。
2. 明确“S 臂不是真正 set-to-set，只是 slot-wise 连续坐标/几何 bias”，并把“集合结构”限定在 §8.2（M2）。

### §2 数据与表征

1. **参考基线**：把“参考上限 27.72”改为“参考基线（VAE recon 27.72 manifest / val64 27.746 / val512 27.447）；不是上限”。
2. **几何元数据**：说明 μ/σ 是**全局 per-slot 可学习参数**（不是 per-sample 预测），因此 S 臂不是完整的 set-to-set；如未来要生成 μ/σ，另立预注册。
3. 补充 `eval_caps_v2.json` 的 32 条 caption 位置说明（6/11/15 分布），并规定 C2/C3 用哪个 caption 文件（M8/N10）。

### §3 生成器规格

1. **§3.1 公式**：按 M17 写死 σ 的 `mean(dim=-1)` 各向同性公式，或改代码为逐轴公式；二者只能选一个。
2. **§3.2 唯一区别**：改为“位置编码/几何 attention 实现不同；两臂共享文本路径、数据、步数、batch/lr/seed（并按 M1 共享初始化与数据/噪声序列）；参数量差 +0.35%（84.47M vs 84.77M），在 ±2% 内”；不要再说“参数完全相同”。
3. **§3.4 配置**：更正 width=560 与 a30/dit w576 的区别；给出两臂参数量表；若决定用 w576 也明确写出并统一修改 §6 预算。
4. **§3.3 S0**：明确可选、另计预算（N3），并在 §9 产物中加 `_setgen_bench` S0 结果。

### §4 训练配方

1. 按 M6 统一 warmup/EMA/val 监控/val_batch/val_every；给出每臂的完整 CLI。
2. 按 M1 增加 `--init_seed`、`--data_seed` 和 fairness 检查。
3. 把“同 seed”改成“每臂自身的 seed + 跨臂共享初始化/数据 Generator”的精确表述。
4. 明确 `model_best.pt` 的权重种类（EMA 或 raw）及选择指标；禁止从正式评测集重新选 checkpoint。

### §5 评测口径

1. **§5.1**：改为“`eval_val_flow.py` 在 val[256:768] 512 张上，固定 seed 20240101、固定 val_batch=32、固定随机 z0/t（不是 t 网格），输出逐图 loss + 均值 + paired bootstrap 95% CI”；C1 不适用训练内 `eval_val_raw` 的 val[:256]。
2. **§5.2**：写 `_b0_quality_floor.py` 的精确公式、`eval_caps_v2.json`、64 图盲看脚本/评分表；C2 采用 per-arm R。
3. **§5.3**：改为 `scripts/eval_f1_generator.py`；明确 CMMD=RBF MMD²、KID-CLIP=degree3 多项式 MMD²、caption-grouped paired bootstrap、参考 `images_256.npy[val[256:768]]`；`pi/eval/metrics.py` 不参与。
4. **§5.4**：C1/C2/C3 全部给 CI（C1 paired bootstrap；C2 caption bootstrap；C3 caption cluster bootstrap）；比例用 Wilson；G2 两个轴 Holm。
5. **§5.5**：补盲看/对照网格生成脚本与存放路径。

### §6 预算与云端需求

1. 按 M14 重算：C1-20k、C1-30k（替换不叠加）、C2、C3、S0（可选，另计）分列；给出加法公式和总 GPU·h。
2. 明确 4090 SKU/TGP（如 RTX 4090 24GB desktop；若 5090 则另写）、实例 ID、driver/CUDA/torch；4–5× 只作上界，正式前要实测。
3. 采样阶段 128/512 图按 `sample_v3.py` 单图循环估算，不要用训练 fwd+bwd 的 ms/it 直接乘。

### §7 本地准备清单与冻结要求

1. 按 M15 补全 SHA256 清单（代码/脚本/数据/text_emb/eval_caps/VAE/images_256/派生 split）与 `git commit`、`git status` 干净要求。
2. 新增 `pilot_manifest.json`/`smoke_manifest.json`（`non_formal:true`），把 pilot/smoke 与正式表隔离；当前 pilot 的 width128/全量数据 300 步与 §7 文字不一致，需改文字或重跑（N5）。
3. 状态列回填实测（L1–L7 的 PASS 值、路径、生成时间），不要留“待回填”。

### §8 诚实边界

1. **§8.1**：按 M16 修正“C2 NO-GO 否定函数基元”的越界表述；把“后者已被 C2 NO-GO 否定”改成“C2 在本项目当前预算下 NO-GO，不能证明函数基元路线原则上不可能（docs/49 §5）”。
2. **§8.2**：保留“K=64 固定、不是完整集合”的限定；建议把“S 臂的集合主要是无序内容 token + 可学习几何元数据”改为“S 臂是带全局 per-slot 几何参数的 slot-wise 生成器，不是真正无序集合；真正的集合生成另立预注册”。
3. **§8.5**：单 seed 改为 2 seeds 或明确单 seed 描述性；把“补 seed 规则事先写死”替换为 M4 的具体规则。
4. **§8.6**：保留“不构成 π 架构成功”，并补一句“F1 的 NO-GO 也不等于函数基元路线失败”。

### §9 产物清单

1. 增加 `scripts/eval_val_flow.py`、`scripts/eval_f1_generator.py`、`scripts/make_blind_sheet.py`、`scripts/_setgen_fairness.py`（M1/M3/M10/M12）。
2. 增加 `runs/f1_setgen/freeze_manifest.json` 的 schema 说明与 `runs/f1_setgen/c1_curve.json`/`c2_r.json`/`c3_metrics.json`/`verdict.json`。
3. 把 `docs/52` 明确为 Phase L 结果文档，并列出 `runs/setgen_prep/` 全部产物（当前 docs/52 尚未创建，v1.1 应确认其存在或列为待交付）。
4. 把内部 C3 改名后的产物路径统一（N2）。

---

## 9. 审计边界（检查了什么/没检查什么）

### 已检查

- [docs/51 v1.0](../../docs/51_NO-GO分支_F1_VAE特征集合生成器_预注册.md) 全文 219 行；
- [docs/43](../../docs/43_架构下一步路线图.md) §6（C2/C3/C4，约 270–322 行）与 §11（约 439–477 行）；
- [docs/50](../../docs/50_C2重建GoNoGo_结果.md) 全文，重点 §9（143–151 行）；
- [docs/49](../../docs/49_C2重建GoNoGo_预注册.md) 全文（预注册格式/M1–M8/统计口径）；
- [docs/47](../../docs/47_阶段审查_20k之后_30k还是转下一步.md) §4.2（B0 判据）与 [docs/48](../../docs/48_B0_C_A30执行结果与裁决.md) §1/§2/§3（B0、seed 方差、实测 throughput）；
- `pi/models/set_gen.py` 全文 200 行；`git diff -- pi/models/arms_v2.py scripts/train_v2_fast.py`（仅工厂 choices 改动）；
- `scripts/_setgen_smoke.py`、`runs/setgen_prep/smoke/smoke.json`、`runs/setgen_prep/smoke/bench_local.json`；
- `runs/setgen_prep/data/vae_ref_512.md`、`runs/setgen_prep/data/latent_audit.json`、`scripts/audit_vae_fallback.py`；
- 额外只读核对：`scripts/_b0_quality_floor.py`、`scripts/sample_v3.py`、`scripts/eval_protocol_v2.py`、`scripts/eval_kid_clip.py`、`pi/eval/metrics.py`、`runs/real/qwen15k/eval_caps_v2.json`/`caps_v2.json`/`split_v2.json` 的索引映射、`runs/_qwen15k/a30_dit_ref/model.pt` 的 width、`runs/setgen_prep/pilot/*/model.pt` 的 args。

### 未检查（明确边界）

- **未运行正式训练/Phase C**：没有服务器，未产生任何正式 C1/C2/C3 指标；所有判断基于静态协议与已有本地产物。
- **未重跑 smoke/bench/VAE**：直接读取已有 `smoke.json`、`bench_local.json`、`vae_ref_512.md`/`.json`、`latent_audit.json`；只做了只读的参数量/RNG 对照（M1 证据），未改代码或数据。
- **未逐张验证 15,000 latents 的行序**：依赖 `vae_ref_512.md` 的 val64 精确复现与 latent_audit 的 17/17 检查；L1 本身可执行。
- **未审计 Phase C 的云端实现**：4090/5090 的实际吞吐、TGP、驱动、实例可用性未验证；M14 只是协议层面的预算口径审计。
- **未审计 docs/52**：该文件当前不存在（docs/51 §9 计划中）；本审计只审 docs/51 v1.0。
- **未修改**：`docs/51`、`pi/models/*`、`scripts/*`、任何正式结果文件。本文件是本任务唯一写入产物。

---

## 10. 最小行动清单（给 Lead，按顺序）

1. **先解决 M1**：加 `--init_seed`/`--data_seed`，共享初始化、固定数据/噪声序列；跑 `_setgen_fairness.py` 确认两臂前 100 batch 完全一致。
2. **M3/M4/M5**：写 `scripts/eval_val_flow.py`；C1 改 val[256:768] + 2 seeds；固定 collapse/30k 扩展定义。
3. **M6/M17**：统一 `train_v2_fast.py` 的 warmup/EMA best/val slice/val_batch，修正 width 560 vs w576 和 σ 公式。
4. **M7**：C2 用 `_b0_quality_floor.py` 精确公式 + per-arm + 64 图盲看脚本。
5. **M8/M9/M10/M11/M12**：C3 改为 512 val[256:768] caption×1 seed 分布集 + C2 32×4 优势轴；固定 CFG 选择；写 `eval_f1_generator.py`（CMMD 主、KID 附录、caption bootstrap）；G2 加 seed-RMS 守卫。
6. **M13/M14/M15**：写唯一归档矩阵与 STOP；L7 按正式配置实测；冻结 manifest 全量 hash + git commit + pilot 标记。
7. **M16**：修正 §8.1/§1.4 的越界表述。
8. 以上完成后再把 docs/51 从 v1.0 → v1.1，并按 docs/49 的 M6 模式在 `runs/f1_setgen/freeze_manifest.json` 记录协议/代码/数据 hash；**在冻结前不得启动任何 Phase C 正式 run**。
