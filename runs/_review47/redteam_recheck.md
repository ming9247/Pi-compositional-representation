# docs/47 修改后针对性 recheck

> 复核对象：`docs/47_阶段审查_20k之后_30k还是转下一步.md`（313 行；mtime 2026-11-14 13:52:52；SHA256 `8D38B867FED5006CB016D66A52EE13D89CB28FDB8D92D23053060BE8D860820C`）
> 复核性质：只读；唯一写入本文件。按 Lead 指定的 10 点逐条核查，不重复复核已确认的算术。
> 结论：**不能判定为完全通过**。第 2–5、7–9 点已解决；第 1 点只解决了数值区间，A 门整条判据仍不完备；第 6 点有可复文件但存在 checkpoint 配置混淆。**剩余 BLOCKER 1 项、MAJOR 1 项、MINOR 4 项**。

---

## 1. 指定十点逐条结果

| # | 检查点 | 状态 | 证据 |
|---:|---|---|---|
| 1 | §4.2 A 门 PASS/GRAY/FREEZE 互斥完备 | ❌ **未完全解决** | 数值三段已互斥（L193–197、L202），但 PASS 还含 `π_fourier ≤ DiT+0.005`、`（若 2 seeds）≥2×SD_max 且两 seed 同号`、`无坍塌` 三个附加条件；这些条件失败时 GRAY/FREEZE 没有对应分支（见 R-BLOCKER-01） |
| 2 | PASS 与“仅灰区允许 40k”不再矛盾 | ✅ 已解决 | L194 `不授权 40k`；L204 `40k 只在 GRAY（且 40k 是唯一能区分 B1 与噪声的实验）时允许一次；PASS 不授权 40k` |
| 3 | §0.2 9.8× 改为 4.9×（同 10k 步才 9.8×） | ✅ 已解决 | L13：旧 10k 261.7 epoch = 4.9× qwen 20k 53.3；同 10k 步口径 qwen 10k 26.7 vs 旧 10k 261.7 = 9.8×，表述正确 |
| 4 | §2.1 `10k` 列改为 `20k run @10k` 并附独立 10k 口径 | ✅ 已解决 | L72 表头 `20k run @10k / 20k run @20k`；L82 明确本表不是 docs/46 §3.1 的独立 10k run，并列出 1.4944/1.5267/1.5247/1.4959/1.6518 |
| 5 | §2.2/§5 S4 27–36% 说明“同一 20k run 内部段”并给独立口径 25–34% | ✅ 已解决 | L88 表头 `同一 run 10k→20k 内部段`；L94 给 `24.8%–34.1%` 独立口径；L227 S4 给 `25%–34%`；L13 也写明 |
| 6 | §3.2 0.0077 有 `text_sensitivity_pi10.json` 可复 | ⚠️ **部分解决** | 文件存在且 0.0077 可复（`shuffled_minus_correct=0.0077313`）；但 `run=abl_p0_o1_g0 (10k, none+bounded+off)`，而 §3.2 的 20k 行是 `π 20k（fourier+bounded）`，是跨配置比较（见 R-MAJOR-01） |
| 7 | B0 门已定义 R、PASS/GRAY/FAIL 与“B0 只 gate B-full/E1” | ✅ 基本解决，余一个边界重叠 | L171/L210 明写 B0 只 gate B-full/E1；L175–180 定义 `R`、PASS/GRAY/FAIL；但 GRAY 与 FAIL 在 `0.30≤R<0.50` 且盲看 `>50%` 不可辨认时同时成立（见 R-MINOR-01） |
| 8 | “不需要新训练”已改 | ✅ 已解决 | L183 `4 个新的 20k run；不改代码/架构`；L209 `C 不是零训练`；L311 `C 要补跑 4 个 20k run` |
| 9 | §7.1 补新 cosine schedule | ✅ 已解决 | L252 已写“不确定性来自模型族选择 **和 30k/40k 新 cosine 的 LR 轨迹与 20k 不同**（0.75/0.25×base vs 0.50/0×base）” |
| 10 | 其他 MAJOR 是否处理 | ✅ 原 MAJOR 已处理 | MAJOR-01 9.8×→L13；MAJOR-02 10k 列→L72/L82；MAJOR-03 27–36% 口径→L94/L227；MAJOR-04 0.0077→已有 `text_sensitivity_pi10.json`（但见 R-MAJOR-01）；MAJOR-05 schedule→L252；MAJOR-06 B0 门→L171–180；MAJOR-07 新训练→L183/L209/L311；MAJOR-08 STOP 定义→L198–199；MAJOR-09 C 门定位→L186/L211 |

---

## 2. 剩余问题

### R-BLOCKER-01：A 门整体仍不完备——PASS 的附加条件失败时，GRAY/FREEZE 覆盖不到
- **位置**：§4.2 L193–197、L202
- **原句**：
  - L193：`PASS：Δ30 ≥ max(0.025, 0.8×Δ20) 且（若 2 seeds）≥2×SD_max 且两 seed 同号；π_fourier ≤ DiT+0.005；无坍塌 → 保留 B1（小效应层），不授权 40k`
  - L195：`GRAY：max(0.015, 0.5×Δ20) ≤ Δ30 < max(0.025, 0.8×Δ20)`
  - L197：`FREEZE：Δ30 < max(0.015, 0.5×Δ20) 或方向不一致 → 冻结 B1；停止扩步`
  - L202：`以上 PASS/GRAY/FREEZE 三段互斥且完备`
- **问题**：L202 的“完备”只对 **Δ30 的数值区间**成立，没有覆盖 PASS 的其余条件。反例（按文档自己的 Δ20=0.0356，PASS 下界=0.0285）：
  1. `Δ30 = 0.05`（高于 PASS 下界）但 `π_fourier = DiT + 0.010`（超过 +0.005、未到 STOP 的 +0.02）：PASS 因 π 条件失败，GRAY 因 0.05≥0.0285 不成立，FREEZE 因 0.05≥0.0178 不成立，STOP 因 0.010<0.02 不成立——**无任何类别**。
  2. `Δ30 = 0.05`、两 seed 同号但 `SD_max` 很大（2×SD_max>0.05）：PASS 的显著性条件失败，同样没有 GRAY/FREEZE 分支。
  这意味着“互斥且完备”不成立，A 结果仍可能出现无法归档的情形。
- **建议改法**：把 PASS 的全部条件纳入判定表，并把“Δ30 达到 PASS 数值但其他条件不满足”显式归入 GRAY（或新增“GRAY/REJECT”分支）。例如：
  - `PASS = Δ30 ≥ max(0.025,0.8×Δ20) 且（若2 seeds）≥2×SD_max且同号 且 π_fourier≤DiT+0.005 且无坍塌`
  - `GRAY = [max(0.015,0.5×Δ20) ≤ Δ30 < max(0.025,0.8×Δ20)] 或 [Δ30 ≥ max(0.025,0.8×Δ20) 但 PASS 其他条件不满足且未触发 STOP]`
  - `FREEZE = Δ30 < max(0.015,0.5×Δ20) 或方向不一致`
  并删除或改写 L202 的“完备”声明，直到三支真正覆盖全部组合。

### R-MAJOR-01：`text_sensitivity_pi10.json` 的 10k checkpoint 与 20k 对照不是同配置，0.0077→0.0165 的“2.1× 增长”为跨配置比较
- **位置**：§3.2 L146；`runs/_review47/text_sensitivity_pi10.json`
- **原句**：`10k 探针的 correct-vs-shuffled 差 0.0077，20k 为 0.0165，约 2.1×，方向在增长；10k 数据见 runs/_review47/text_sensitivity_pi10.json，同协议前 200 张 val`
- **问题**：文件里明确写 `run: abl_p0_o1_g0 (10k, none+bounded+off)`，checkpoint 为 `runs/_qwen15k/abl_p0_o1_g0/model_best.pt`；而 §3.2 表 L137 的 20k 模型是 `π 20k（fourier+bounded）`（`abl20_p1_o1_g1`，best val 1.0762）。因此 0.0077→0.0165 同时混合了 **训练预算（10k→20k）** 和 **位置/geo 配置（none+bounded+off → fourier+bounded+cap）**，不能作为同配置的预算趋势证据。文件与数值可复，但结论支撑不足。
- **建议改法**：要么补一个 10k `fourier+bounded` 的文本敏感性 JSON（同协议），再比较；要么把 L146 改成“10k 另一配置的参考值；不能据此判断同配置随预算增长”，并删除“方向在增长”的推断。

### R-MINOR-01：B0 的 GRAY 与 FAIL 在“R 0.30–0.50 且盲看 >50% 不可辨认”时同时成立
- **位置**：§4.2 L178–180
- **原句**：L178 `PASS：R ≥0.50 且盲看 ≥50% 可辨认为物体/场景`；L179 `GRAY：0.30 ≤ R <0.50 → 只做 128 图 CMMD/CLIP 辅助`；L180 `FAIL：R <0.30 或盲看 >50% 不可辨认`
- **问题**：若 `R=0.4` 且盲看 `60% 不可辨认`，GRAY（0.30≤R<0.50）和 FAIL（盲看>50%）同时成立；没有优先级规则，B0 门仍可能被判两次。
- **建议改法**：加“FAIL 优先于 GRAY 和 PASS；盲看不可辨认 >50% 直接 FAIL；R<0.30 也直接 FAIL；其余按 R 分档”。并明确盲看阈值是“>50% 不可辨认”还是“≥50% 可辨认”的边界。

### R-MINOR-02：A 门未携带 next_step_audit 的“C 的 SD_max≥0.02 时 A 必须跑 2 seeds”触发条件
- **位置**：§4.2 L193；`next_step_audit.md` §3.4 L318
- **原句**：docs/47 L193 `PASS：... 且（若 2 seeds）≥2×SD_max 且两 seed 同号 ...`；next_step L318 `若 C 的 SD_max ≥0.02，则 A 必须直接跑 2 seeds，不能用单 seed 判`
- **问题**：docs/47 的 A-min 默认“各 1 seed”（L192、§4.1 L163），但只说“若 2 seeds”的判据，没有说明何时升级到 2 seeds；如果 C 的 SD_max≥0.02，按 next_step 的要求 A 直接跑 1 seed 是不合规的。预注册没有闭环。
- **建议改法**：在 §4.2 A-min 前加一句“若 C 的 SD_max≥0.02，A 改为 2 seeds/臂，A 门按 2-seed 判；否则 1 seed”；并在 §4.1 A-min 成本中注明可能翻倍。

### R-MINOR-03：README / docs README / docs06 的摘要仍只写“27–36%”，没有带“同一 20k run 内部段/独立 10k 口径 25–34%”
- **位置**：`README.md` L35–36、`docs/README.md` L5、`docs/06_版本进度.md` L41
- **原句**：`20k→30k 收益只剩 10k→20k 段的 27–36%` / `20k→30k 仅为前一个 10k 的 27–36%`
- **问题**：docs/47 已修正为“同一 20k run 自身 10k→20k 内部段 27%–36%；独立 10k run 口径约 25%–34%”，但三份摘要仍只保留 27–36%，其中 docs/06 用“前一个 10k”容易被读成独立 10k run。属于跨文档同步的小问题，不影响 docs/47 正文。
- **建议改法**：三处统一改为“同一 20k run 内部 10k→20k 段 27–36%（独立 10k run 口径约 25–34%）”，至少 docs/06 加“内部段”。

### R-MINOR-04：上游 `next_step_audit.md` 仍保留已过时的“都不需要新训练”和旧 A PASS“可考虑一次 40k”
- **位置**：`runs/_review47/next_step_audit.md` L344/L428 与 L324
- **原句**：L344 `B 和 C 都不需要新训练`；L428 `两者都不需要新训练`；L324 `PASS ... 可考虑一次 40k 确认（仅最佳配置，非默认）`
- **问题**：docs/47 已修正，但读者若继续引用 next_step_audit，会得到与新 docs/47 相反的结论（C 实际要补 4 个 20k run；PASS 不授权 40k）。这是审计产物未同步，不改变 docs/47 的通过判定，但建议一并清理，避免下一轮再引用旧口径。
- **建议改法**：把 next_step_audit 中上述两处改为与 docs/47 L183/L209/L311 和 L194/L204 一致；若暂不改，在 next_step_audit 顶部加“以 docs/47 修订版为准”的提示。

---

## 3. 修订后仍通过的点（不重复算术）

- §2.1 L72/L82 的 `20k run @10k` 与独立 10k 值两套口径已清楚分开。
- §2.2 L94 的 27–36% 已限定为“同一 20k run 内部段”，并给出独立 10k 口径 24.8%–34.1%；§5 S4 L227 对应 25%–34%，可接受（四舍五入）。
- §0.2 L13 的 4.9×/9.8× 关系正确；尾部增量已改为三 run 范围 −0.055→−0.021。
- §3.2 的 0.0077 文件存在且数值可复；但存在 R-MAJOR-01 的配置混淆。
- 旧 80k 对照、生成探针 RMS 范围、PCA/重复度等此前已核对过的算术不再重复。
- 修订后 `next_step_audit.md（无 JSON）`、`text_sensitivity_pi10.json`、`gen_probe_seeds*` 已在 docs/47 的产物清单中列明（L5、L301–303）。

---

## 4. 给 Lead 的结论

- **剩余 BLOCKER：1 项**（R-BLOCKER-01，A 门整体仍不完备；L202 的“互斥且完备”只对 Δ30 数值区间成立）。
- **剩余 MAJOR：1 项**（R-MAJOR-01，0.0077 的 10k checkpoint 是 `abl_p0_o1_g0` 的 none+bounded+off，而 20k 对照是 `fourier+bounded`；可复但不支持同配置“2.1× 增长”）。
- 其余为 MINOR（B0 GRAY/FAIL 重叠、A 的 2-seed 触发条件缺失、三份摘要未同步 25–34% 口径、next_step_audit 旧句）。
- **判定：不通过（仍需修 1 BLOCKER + 1 MAJOR）**；修完 R-BLOCKER-01 和 R-MAJOR-01 后可视为通过（其余 MINOR 可随后清理）。
