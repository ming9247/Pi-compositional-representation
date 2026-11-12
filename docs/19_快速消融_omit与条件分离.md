# 19 快速消融：omit 强度与“条件分离 keep_shape”

> ⚠️ **审查修正（docs/23 R4，2026-11-07）**：本文 §0 的结论**限于“完整联合 prompt + cfg=3”**，且均为单训练种子（seed0）。未评估 partial 模型的“求交”（分因子组合）推理用途；相关零训练测试见 docs/23 A1a / A1b。

> 日期 2026-11-07　｜　状态：**已执行完毕；负结果（所有 partial-condition 变体都救不回 G2，B0 最好）**
> 任务：mo2 色×形共现相关（systematicity），见 docs/17；正式对照（B0 vs Ours@0.3）见 docs/18。
> 主问题：docs/18 里 Ours(omit=0.3) 把 G2 从 0.475 打到 0.000。**换 omit 强度(0.1/0.2) 或做“条件分离 keep_shape”能否救回 G2？**

---

## 0. 一句话结论

**都不能救回。** 5 个 run（同 tokenizer_mo2、单训练种子 seed0、cfg3.0/steps60、G1 5 种子、G2 10 种子）：

- **B0_s0（omit=0）：G2 = 0.475，是全场最好。**
- **omit01（omit=0.1）：G2 = 0.050**；**omit02（omit=0.2）：G2 = 0.010**；**ours_s0（omit=0.3）：G2 = 0.000** —— omit 越强越差，**任意强度的 partial conditioning 都显著低于 B0**。
- **sep_keepshape（omit=0.3 但只省颜色、形状永不省）：G2 = 0.085**，虽是消融里“最不差”的，但仍远低于 B0（Δ=−0.390）。它的机制很有意思：**形状准确率升到 0.792，但颜色准确率塌到 0.292**——条件分离只是把“牺牲哪个属性”对调了，净 G2 仍≈0。

**结论：partial conditioning 不是提升组合泛化的杠杆（在本任务上反而显著有害）；B0（全文本条件）才是 G2 最高的一臂。** 这也解释了 docs/18：不是 omit=0.3 选大了，而是**任何 omit 都伤 G2**。

---

## 1. 消融臂（均 seed0，同 tokenizer_mo2，22000 步 batch64 lr2e-4 text_drop0.1）

| 臂 | omit_prob | omit_mode | 说明 | run 目录 |
|---|---|---|---|---|
| B0_s0 | 0.0 | all | 全条件基线（沿用 docs/18 的 formal/b0_s0） | runs/gen_mo2_b0 |
| ours_s0 | 0.3 | all | 每词独立省略（docs/18 的 ours_s0） | runs/gen_mo2_ours_s0 |
| omit01 | 0.1 | all | 弱省略 | runs/gen_mo2_omit01 |
| omit02 | 0.2 | all | 中省略 | runs/gen_mo2_omit02 |
| sep_keepshape | 0.3 | **keep_shape** | 只省颜色词，**形状词永不省**（避免学出尖锐 p(shape\|color)） | runs/gen_mo2_sep_keepshape |

实现：`train_gen_mo.py --omit_mode {all,keep_shape}`（默认 all，旧行为不变）；keep_shape 文本如
「a red cube and a cylinder」「a sphere and a capsule」（5000 采样形状词缺失=0；all 模式同条件缺失≈1994）。

---

## 2. 评估协议

同 formal v1：**cfg=3.0、steps=60；G1 test_seen 40 场景 × 5 生成种子(0–4)；G2 test_heldout 40 场景 × 10 生成种子(0–9)**
（每留出组合 100 张）。判级 `SceneJudge`，5 份 eval **真值校准 both=1.000**；命中口径 both=两物体 (hue,shape) 同时正确。
统计：`scripts/compare_ablation.py` 从各 eval.json 的 per-seed preds 重算 (场景,生成种子) 命中，做**各臂 vs B0_s0 配对 bootstrap**（按 (场景,生成种子) 对齐，B=10000）。

---

## 3. G2 对比表（含 G2 counter 物体分解）

| 臂 | G1 both | **G2 both** | counter hue | counter shape | counter paired | snap 率 | partner paired |
|---|---|---|---|---|---|---|---|
| **B0_s0** | 1.000 | **0.475** | 0.950 | 0.525 | 0.475 | 1.000 | 1.000 |
| ours_s0 (0.3) | 1.000 | **0.000** | 0.927 | 0.072 | 0.000 | 1.000 | 1.000 |
| omit01 (0.1) | 1.000 | **0.050** | 1.000 | 0.050 | 0.050 | 1.000 | 1.000 |
| omit02 (0.2) | 1.000 | **0.010** | 0.955 | 0.055 | 0.010 | 1.000 | 1.000 |
| sep_keepshape (0.3, keep_shape) | 1.000 | **0.085** | **0.292** | **0.792** | 0.085 | 1.000 | 1.000 |

**G1 全部 1.000**（都学会了已见任务，非坍塌）；**snap 率全部 1.000**（画错的形状 100% 落回该色 canonical 形）；
**partner 物体全部 1.000**（另一个已见物体不受影响）。

---

## 4. 各臂 vs B0_s0 的配对 bootstrap（G2 both，按场景&生成种子对齐，n_units=400）

| 臂 | Δ(G2) = Ours_arm − B0 | 95%CI |
|---|---|---|
| ours_s0 (0.3) | −0.4750 | [−0.5250, −0.4275] |
| omit01 (0.1) | −0.4250 | [−0.4725, −0.3775] |
| omit02 (0.2) | −0.4650 | [−0.5125, −0.4175] |
| **sep_keepshape** | **−0.3900** | **[−0.4475, −0.3325]** |

所有 Δ 的 95%CI 都远在 0 以下 ⇒ **每一个 partial-condition 变体都显著差于 B0**。

---

## 5. 机制分解（为什么 keep_shape 也救不回）

- **omit(all) 变体**：hue 保持高（0.93–1.00），但 **shape 塌到 0.05–0.07** —— 模型学会“从颜色推断形状”的
  尖锐 p(shape|color)，反规范形状词被“解释掉”、掰回 canonical 形状。omit 越强形状越差。
- **sep_keepshape（只省色）**：反过来——**shape 升到 0.792**（形状词总在场，形状控制强），但 **hue 塌到 0.292**：
  现在轮到“从形状推断颜色”的尖锐 p(color|shape)，反规范颜色词被解释掉。**净 G2 仍 0.085**。
- **对称性洞察**：**哪个属性在训练里“可省”，模型就更依赖另一个属性去推断它**；无论省色还是省形，都会让
  “被省略维度”在被反规范提示时失效。partial-condition 只是把失效维度在 色/形 之间搬来搬去，**组合泛化净收益为负**。
- **B0（全条件）反而是 G2 最高**：它同时看色和形两个词，保留了一部分“形状词独立定形 / 颜色词独立上色”的能力
  （shape 0.525、hue 0.95），所以能正确拼出约 47.5% 的反规范组合。

> 与 docs/18 合并的结论：**“partial conditioning 提升组合泛化”的假设被三组消融一致否定**。问题不在 omit 强度，
> 而在 partial conditioning 本身会把“联合绑定”学得更死；**要提升 G2，方向应在任务/架构/表征，而不是 omit 训练。**

---

## 6. 诚实边界

1. **单训练种子（seed0）配对**：各消融 vs B0_s0 为同种子配对；未做多种子（快速消融，成本考虑）。方向（Δ 全负、CI 远离 0）明确，但**具体 G2 数值**不宜当“真值”，仅供“B0 明显最好、omit 均有害”的定性判断。
2. B0_s0 / ours_s0 直接复用 docs/18 formal 的同协议 eval（同 tokenizer、同 cfg/steps/种子），非重跑；口径一致。
3. 只测了 omit∈{0.1,0.2,0.3} 与一种 keep_shape；未测“只省形状 / omit 0.05”等更细粒度。
4. 判级物体区域参考近邻，真值校准 1.000；对属性互换敏感、对模糊不敏感；未调 eval 口径。
5. 结论限于 mo2 色×形强相关任务（canonical 20 / counter 20）；跨任务外推需再验。

---

## 7. 复现命令

```powershell
$py = "D:\Pi\.venv\Scripts\python.exe"; cd D:\Pi
& $py scripts\smoke.py
# 三臂训练（各 ~12min；B0_s0/ours_s0 已在 docs/18 训好）
& $py scripts\train_gen_mo.py --steps 22000 --batch 64 --lr 2e-4 --text_drop 0.1 --omit_prob 0.3 --omit_mode keep_shape --seed 0 --prefix mo2 --tokenizer D:\Pi\runs\tokenizer_mo2\tokenizer.pt --out D:\Pi\runs\gen_mo2_sep_keepshape
& $py scripts\train_gen_mo.py --steps 22000 --batch 64 --lr 2e-4 --text_drop 0.1 --omit_prob 0.1 --omit_mode all --seed 0 --prefix mo2 --tokenizer D:\Pi\runs\tokenizer_mo2\tokenizer.pt --out D:\Pi\runs\gen_mo2_omit01
& $py scripts\train_gen_mo.py --steps 22000 --batch 64 --lr 2e-4 --text_drop 0.1 --omit_prob 0.2 --omit_mode all --seed 0 --prefix mo2 --tokenizer D:\Pi\runs\tokenizer_mo2\tokenizer.pt --out D:\Pi\runs\gen_mo2_omit02
# 3 份 eval（G1 5 种子 / G2 10 种子 / cfg3 steps60）
foreach($k in @{sep_keepshape="gen_mo2_sep_keepshape";omit01="gen_mo2_omit01";omit02="gen_mo2_omit02"}.GetEnumerator()){
  & $py scripts\eval_multiobject_v2.py --ckpt "D:\Pi\runs\$($k.Value)\gen.pt" --tokenizer D:\Pi\runs\tokenizer_mo2\tokenizer.pt --prefix mo2 --seeds_g1 0 1 2 3 4 --seeds_g2 0 1 2 3 4 5 6 7 8 9 --steps 60 --cfg 3.0 --outdir "D:\Pi\runs\multiobject_v2\ablation\$($k.Key)"
}
# 汇总 + 报告图
& $py scripts\compare_ablation.py
```
产物：`runs/multiobject_v2/ablation/summary.json`、`runs/multiobject_v2/ablation/report.png`、
`runs/multiobject_v2/ablation/{sep_keepshape,omit01,omit02}/eval.json`。
