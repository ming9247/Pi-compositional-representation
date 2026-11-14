# docs/47 修订后最终 recheck

> 复核对象：`docs/47_阶段审查_20k之后_30k还是转下一步.md`（318 行；mtime 2026-11-14 14:00:50；SHA256 `9EBE8B4B2F3FC1208627FC0A81FC29930EEE192801002F6FD1FFFA7959A6AC73`）
> 复核性质：只读；唯一写入本文件。仅针对 Lead 指定的 6 项修正做最终核对，不重复已确认的算术。
> **结论：BLOCKER 0 项、MAJOR 0 项——通过（仅 MINOR/NIT）。**

---

## 1. 指定修正逐条核验

| # | Lead 的修正声明 | 结果 | 证据 |
|---:|---|---|---|
| 1 | §4.2 A 门改为 STOP → FREEZE → PASS → GRAY 优先级，GRAY 兜底，并明确 Δ30 达标但 `π_fourier>DiT+0.005` 或 2-seed 显著性不足归 GRAY | ✅ **已解决** | L193–207：先 STOP（L194–195）→ FREEZE（L196）→ PASS（L197–200）→ GRAY「其余全部情况」（L201–202）；L207 再次明示高 Δ30 但 π 条件/2-seed 显著性不满足归 GRAY。优先级顺序消除了上一轮的空洞/重叠。 |
| 2 | §3.2 新增同配置 10k `fourier+bounded` 探针，`correct-vs-shuffled=0.00755`，与 20k 同配置 0.0165 比较 | ✅ **文件与数值已到位**（附 1 个 MINOR 元数据建议） | `runs/_review47/text_sensitivity_pi10_fourier.json` 存在：`run=abl_p1_o1_g0 (10k, fourier+bounded+off)`、`shuffled_minus_correct=0.0075502`；checkpoint `runs/_qwen15k/abl_p1_o1_g0/model_best.pt` 存在。docs/47 L146 写 `0.00755`、20k `0.0165`、`约2.2×`，2.2× 正确（0.0164937/0.0075502=2.18）。 |
| 3 | B0 GRAY/FAIL 边界改为 FAIL 优先（盲看>50% 或 R<0.30），GRAY=0.30≤R<0.50 且盲看≤50% | ✅ **已解决** | L178–180：PASS `R≥0.50 且盲看≥50% 可辨认`；GRAY `0.30≤R<0.50 且盲看≤50%`；FAIL `R<0.30 或盲看>50% 不可辨认`。FAIL 条件优先于 GRAY。 |
| 4 | §4.2 加注 C 的 `SD_max≥0.02` 时 A 必须 2 seeds | ✅ **已解决** | L204：`若 C 的 SD_max ≥0.02，A-min 必须直接跑 2 seeds（约 5–6 h），不得用单 seed 判`。 |
| 5 | README/docs README/docs06 同步“独立 10k run 口径 25–34%” | ✅ **主体已同步**（docs/06 详细小节有 1 个 MINOR 遗留） | README L35、docs/README L5、docs/06 L32 均已出现“独立 10k run 口径 25–34%”。但 `docs/06_版本进度.md` L41 的详细 v0.21 条目仍写“前一个 10k 的 27–36%”，未带 25–34%，见 MINOR-02。 |
| 6 | next_step_audit 删除“都不需要新训练/可考虑一次 40k”旧句 | ✅ **已解决** | `runs/_review47/next_step_audit.md` L344 已改为“B 只采样，C 补跑 4 个 20k run”；L346 写“C 不是零训练”；L428 写“C 要补跑 4 个 20k run”；L271/L324 的 A PASS 已写“不授权 40k”，不再出现“可考虑一次 40k”。 |

---

## 2. 剩余 MINOR / NIT（不影响通过）

### MINOR-01：`text_sensitivity_pi20.json` 缺少 checkpoint/run 元数据，“20k 同配置”无法从产物层面独立证明
- **位置**：`runs/_review47/text_sensitivity_pi20.json`；docs/47 L146
- **原句**：L146 `10k 的 fourier+bounded 探针 ... 20k 同配置为 0.0165`
- **问题**：新增的 10k 文件有 `run=abl_p1_o1_g0 (10k, fourier+bounded+off)` 与 `checkpoint` 字段；但 `text_sensitivity_pi20.json` 只有 `correct/shuffled/null` 三个数值，没有 `checkpoint` 或 `run` 字段。若 20k 侧实际是 `abl20_p1_o1_g1`（+geo cap）而 10k 是 `abl_p1_o1_g0`（off），则仍混入了 B3 geo cap 变量。当前只能说是“数值上可复”，不能从产物证明完全同配置。
- **建议**：给 `text_sensitivity_pi20.json` 补 `checkpoint`、`run`、`val_split`、`seed`、`protocol` 字段；若实际是 `abl20_p1_o1_g1`，建议改用 `abl20_p1_o1_g0` 或注明 cap 变量。

### MINOR-02：docs/06 的 v0.21 详细小节仍保留旧的“前一个 10k 27–36%”
- **位置**：`docs/06_版本进度.md` L41
- **原句**：`20k→30k 仅为前一个 10k 的 27–36%；30k→40k 仅 7–13%`
- **问题**：同一文件 v0.21 摘要表 L32 已同步“独立 10k run 口径 25–34%”，但详细条目 L41 未同步；读者若只看详细条目会得到旧的独立 10k 口径。
- **建议**：L41 改为“同一 20k run 内部 10k→20k 段 27–36%（独立 10k run 口径 25–34%）”。

### NIT-01：docs/47 L129 的“100 步、CFG 2.0”仍写得像 π/DiT 都有
- **位置**：docs/47 L129
- **原句**：`当前 π/DiT 的跨 caption RMS 只有换 seed 的 8%–16%，且 100 步、CFG 2.0 仍是抽象纹理`
- **问题**：L125 已明确“π：30/100 步、CFG 2.0；DiT：仅 30 步 CFG 1.0 抽检”，L129 仍用“π/DiT”共享“100 步、CFG 2.0”。建议加“（π）”限定，避免与 L125 自相矛盾。

### NIT-02：B0 的“盲看 ≤50%”需要明确是“不可辨认比例”还是“可辨认比例”
- **位置**：docs/47 L179
- **原句**：`GRAY：0.30 ≤ R < 0.50 且盲看 ≤50%`
- **问题**：PASS 用“盲看 ≥50% 可辨认为物体/场景”，GRAY 只写“盲看 ≤50%”，读者无法确定这个 50% 是“可辨认率”还是“不可辨认率”；若按可辨认率理解，GRAY 与 FAIL 的“盲看>50% 不可辨认”会重叠。建议定义 `U=不可辨认比例`，PASS `U≤50%`、GRAY `U≤50%`、FAIL `U>50%`。
- **建议**：在 L179/L180 统一写“不可辨认比例 U”。

### NIT-03（外围）：`next_step_audit.md` L355 的“27%–36%”仍为旧表述，未带 25–34% 口径
- **位置**：`runs/_review47/next_step_audit.md` L355
- **原句**：`20k→30k 的收益只剩 10k→20k 的 27%–36%`
- **问题**：docs/47 和 README 系列已同步 25–34%，该审计文件未同步；不影响 docs/47 通过判定。
- **建议**：改为“同一 20k run 内部段 27%–36%（独立 10k run 口径 25–34%）”。

---

## 3. 结论

- **BLOCKER：0 项**
- **MAJOR：0 项**
- **MINOR：2 项**（`text_sensitivity_pi20.json` 元数据；docs/06 L41 旧句）
- **NIT：3 项**（docs/47 L129 措辞；B0 盲看比例定义；next_step_audit L355 外围同步）

**判定：通过（仅 MINOR/NIT）**。上述 MINOR/NIT 不影响 docs/47 的主结论、预注册主门或“30k 不是默认下一步”的决策；其中 MINOR-01 建议在下次提交前补元数据，以便完整追溯“同配置 10k→20k”比较。

*复核完成；未修改 docs/47 或其他产物，仅写入本文件。*
