# 方案 A 执行结果：系统 / 驱动自检报告（含崩溃根因定位）

- 机器：MECHREVO 机械革命 极光Pro GM6PQ0X（16 GB / RTX 4060 Laptop 8 GB）
- 系统：Windows 11 专业版 23H2（Build 22631.4317）
- 生成：2026-11-15（Asia/Shanghai）
- 权限：非管理员会话；SFC/DISM/转储读取等已通过一次 UAC 提权完成。

> ⚠️ **重要修正**：原报告把 0xD1 归咎于 nvlddmkm；本次用 WER 故障桶 + 转储复核后确认——**本次 0xD1 的实际 faulting driver 是 USB RNDIS 驱动 `usb80236.sys`（函数 RndisSendMessageHandler），不是 nvlddmkm**。nvlddmkm 是另一条独立的 GPU/显示不稳问题（另见下）。

---

## 0. 结论速览

1. **不是 CUDA 爆显存，不是错误命令。** 本次是系统级内核 bugcheck：`0x000000D1 DRIVER_IRQL_NOT_LESS_OR_EQUAL`，参数 `(0xffff86099a51f000, 0x2, 0x1, 0xfffff803bb98393e)`。
2. **本次 0xD1 的根因 = USB RNDIS 驱动 `usb80236.sys`**：WER 故障桶 `AV_usb80236!RndisSendMessageHandler`（访问违例发生在 RNDIS 发送消息处理）。当前机器正通过 **`USB\VID_2717&PID_FF80`（小米手机）USB 共享网络（RNDIS）** 上网，该 "Remote NDIS Compatible Device" 状态 Up / 426 Mbps。
3. **另有一条独立的 GPU/显示不稳问题**：11/8 的 0x141 TDR 故障桶 =`LKD_0x141_Tdr:6_IMAGE_nvlddmkm.sys_Ada_UserOC`（**NVIDIA 驱动 + 用户超频 UserOC**）；11/6 与 11/15 有 `dxgkrnl` 黑屏看门狗 live dump。这条与 nvlddmkm / GPU 超频相关。
4. **系统文件与组件存储完全健康**：SFC 0 损坏、DISM 0 损坏且 RestoreHealth 成功——**排除系统文件损坏型蓝屏**。
5. 现有证据**不支持硬件故障**（WHEA 仅有 11/9、11/2、10/30 的已纠正错误，本次 11/15 无）；也**不是内存耗尽**（本次 12:51 前无 2004 事件；历史 2004 是旧事故）。

---

## 1. 六份内核崩溃报告（WER 故障桶）

| 报告时间 | 类型 | 故障桶 BucketId | 含义 |
|---|---|---|---|
| 11/6 19:43 | 1a8 | `LKD_0x1A8_LONG_POWER_PRESS...dxgkrnl!DISPLAYSTATECHECKER::CreateBlackScreenLiveDump` | 显示黑屏看门狗 / 长按电源 |
| 11/6 19:43 | 1b8 | `LKD_0x1B8_NV_Blackscreen_Blackbox_dxgkrnl!DxgCreateLiveDumpWithDriverBlob` | NVIDIA 黑屏黑匣子（显示驱动） |
| 11/8 15:56 | **0x141** | `LKD_0x141_Tdr:6_IMAGE_nvlddmkm.sys_Ada_UserOC` | **GPU TDR，nvlddmkm + 用户超频** |
| **11/15 12:56** | **0xD1** | **`AV_usb80236!RndisSendMessageHandler`** | **USB RNDIS 驱动访问违例（本次蓝屏）** |
| 11/15 12:56 | 1a8 | dxgkrnl 黑屏 live dump | 显示黑屏看门狗 |
| 11/15 12:56 | 1b8 | NVIDIA blackscreen blackbox | 显示驱动黑屏黑匣子 |

> 关键：11/15 的 0xD1 与 11/8 的 0x141 是**两条不同驱动链路**——前者 usb80236(USB RNDIS)，后者 nvlddmkm(GPU)。

---

## 2. 目标设备证据（USB RNDIS）

- 设备：`Remote NDIS Compatible Device`，实例 `USB\VID_2717&PID_FF80&MI_00`（VID_2717 = 小米；典型为**手机 USB 网络共享**）。
- 另有 `Remote NDIS Compatible Device #2` 状态 Unknown（历史幽灵实例，可清理）。
- 当前网络适配器 **"以太网"（Remote NDIS Compatible Device）状态 Up / 426 Mbps** —— 正在用手机 USB 共享上网。
- 驱动：`usb80236.sys` 文件版本 **10.0.22621.3447（2024/7）**，低于系统 UBR(4317)，属可更新范围内。

---

## 3. 本次已实际执行的修复/检查（管理员）

| 项 | 结果 |
|---|---|
| SFC /scannow | `[SR] Repairing 0 components` / Repair complete；**Total Detected Corruption: 0** |
| DISM /CheckHealth + /ScanHealth | 未检测到组件存储损坏 |
| DISM /RestoreHealth | 还原操作已成功完成（numCorruptions=0） |
| 崩溃转储 | `C:\Windows\Minidump\111526-10859-01.dmp`（4,815,888 B，PAGEDU64）已复制到 `D:\Pi\crash_dumps\` |
| WER 报告 | 已提取 6 份内核报告故障桶，定位到 usb80236!RndisSendMessageHandler |
| 转储策略 | 已由「小转储(3)」改为「自动(7)」，下次可抓更完整信息 |

结论：**系统文件/组件存储健康**，问题在驱动层。

---

## 4. 两个独立问题与针对性处理

### 问题 A：本次 0xD1 —— USB RNDIS 驱动（usb80236.sys）
处理：
1. **更新 Windows**（usb80236.sys 由 10.0.22621.3447 升到最新）。
2. 排查/更换手机 USB 共享：换数据线、换 USB 口（优先直连主板口，避开 Hub）；或改用 **Wi‑Fi 热点**替代 USB 共享；更新手机系统 ROM。
3. 清理幽灵设备 `Remote NDIS Compatible Device #2`。
4. 若仍复现：在设备管理器卸载该 RNDIS 设备并重新插入，观察是否必现；必要时在复现前用 WinDbg 对自动转储做 `!analyze -v` 二次确认。

### 问题 B：GPU/显示不稳（独立）
处理：
1. **取消 GPU 超频**（故障桶明确 `Ada_UserOC`：如 MSI Afterburner/厂商控制中心的 OC 全部恢复默认）。
2. **DDU 干净卸载 → 装 NVIDIA Studio 稳定版驱动**（不要直接覆盖 595.79）。
3. 把 `TdrDelay`（当前=10，默认 2）**恢复默认**。
4. 关闭 NVIDIA Overlay/ShadowPlay（当前有 2 个 NVIDIA Overlay.exe 在跑）。

---

## 5. 建议长期做法（本地任务）

- 串行化 GPU 任务：同一时刻只留一个 GPU Python 进程；`np.load(..., mmap_mode='r')`；不要在加载 `text_emb.npz`(1.8GB) 时并行跑 VAE。
- 监控：`nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv -l 2`。
- 若再蓝屏：因已改自动转储，可用 WinDbg 打开 `C:\Windows\Minidump\*.dmp`，执行 `.symfix; .reload; !analyze -v`，看 `IMAGE_NAME`/`MODULE_NAME`。

---

## 6. 时间线

| 时间 | 事件 |
|---|---|
| 11/6 19:21 | 2004 内存耗尽(python 26.6GB) |
| 11/6 19:38→19:44 | 黑屏 hang→长按断电，Kernel-Power 41（dxgkrnl 黑屏，GPU 相关） |
| 11/8 15:56 | 0x141 TDR：nvlddmkm + UserOC |
| 11/13~11/15 | nvlddmkm 153/13 多次报错 |
| 11/14 23:59 | 2004 内存耗尽 |
| **11/15 12:51:28** | **6008 意外关机（本次）** |
| **11/15 12:55:41** | **自动重启** |
| **11/15 12:55:52** | **1001 BugCheck 0xD1 → 故障桶 usb80236!RndisSendMessageHandler** |

---

## 7. 与「我用的指令」的关系（诚实说明）

- 未发现 `shutdown`、驱动修改、注册表破坏或删除类命令；DSH 被系统 bugcheck 一并带走。
- 需诚实修正：原报告"头号嫌疑 nvlddmkm"**不完全准确**。本次 0xD1 的实证故障模块是 **usb80236.sys（USB RNDIS）**；nvlddmkm 是并存的另一条 GPU/超频问题。两条都要治理，但本次蓝屏的直接元凶是 USB RNDIS 驱动。
- `TdrDelay=10` 很可能是此前为跑长 GPU 任务所改（非本次），建议复原默认。
