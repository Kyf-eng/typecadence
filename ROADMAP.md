# Docs 打字扩展后续路线图

扩展核心实现负责侧栏自定义输入、标点保真、加载中断恢复和跨三页的真实验收。数据准备与这轮开发同步。当前架构已将核心执行器从 `chrome.*` 扩展宿主解耦，为 1M 参数节奏模型（ONNX）和外部无扩展 CDP CLI 模式铺平道路。

## 并行准备训练和验证数据

公开语料用于建立基线与跨人群对照，小批自录用于校准设备、键盘布局和个体节奏。首轮节奏实验先使用抄写任务，写作过程和后续回改研究使用对应的作文与修订语料。

| 来源 | 用途与纳入条件 |
| --- | --- |
| **KLiCKe** | 主写作语料。用作文日志研究连续写入、即时纠错与回改，用配套抄写日志作对照。Lab 的发布页标注 CC BY 4.0，导入时记录实际资产、下载渠道及适用许可。[作者仓库](https://github.com/terryyutian/KLiCKe-Corpus) · [Lab 发布页](https://the-learning-agency-lab.com/learning-exchange/klicke-dataset/) |
| **Aalto 136M** | 用于键间隔和连续输入的抄写基线，先按参与者抽样。发布方说明可用于研究及非商业用途，并要求署名。[Aalto 数据与条款](https://userinterfaces.aalto.fi/136Mkeystrokes/) |
| **KUPA-KEYS** | 首轮保留为外部验证。用同一参与者的抄写和创作任务检查节奏特征的迁移。数据卡标注 CC BY-NC-SA 4.0。[官方数据卡](https://huggingface.co/datasets/ALTACambridge/KUPA-KEYS) · [采集论文](https://aclanthology.org/2024.lrec-main.938/) |
| **Conijn 修订语料** | 用已发布的修订标签与非文本字段验证即时纠错、回改及片段修订的提取逻辑。[大学数据档案](https://research.tilburguniversity.edu/en/datasets/a-process-oriented-dataset-of-revisions-during-writing/) |
| **ScholaWrite** | 后续研究跨会话长文改稿。使用前后文本、编辑时间戳和修订标签，按发布方的附加使用和分发条款纳入。[论文](https://aclanthology.org/2026.acl-long.1606/) · [数据卡与条款](https://huggingface.co/datasets/minnesotanlp/scholawrite#term-of-use) |

首个交付包含三项。它们可独立于扩展的发布时间推进。

1. **数据与许可清单**记录数据用途、版本、实际下载文件、许可和署名要求。先用小批资产验证字段和使用范围。
2. **统一事件格式与导入样本**记录来源、任务类型、参与者和会话、相对时间、按键按下与抬起、光标和编辑动作。按数据实际暴露的字段导入，保留可重放的小样本。
3. **本地自录方案**安排少量自愿的英文抄写和自由写作会话，在专用测试页手动开始和停止采集。公开语料按写作者留出测试集，自录按会话留出。

## 轨迹修订编排与双参数时序架构

核心系统分为两层协同工作：

1. **轨迹修订编译器（`src/trajectory.ts`）**：
   - 将输入文本编译为满足终稿守恒（`steps.at(-1).after === plan.text`）的按键轨迹，包含基于 QWERTY 物理邻键表与跨手/高频双字母颠倒表的微观手滑注入（滞后 0～2 字符后退格纠错）及可选的宏观草稿重写标记（`[[draft: ... => ...]]`）。
   - 严格执行四条安全红线：不跨段回删（`Enter`/`\n`）、不越过插入左边界、避让 Google Docs 自动更正敏感区（引号/连字符/括号/行首前 3 字符/疑似链接与点号，仅在纯 ASCII 字母词内部注入）、终稿逐字符守恒断言。
2. **双正值节奏预测接口（`src/rhythm.ts`）**：
   - 训练与推理目标采用严格正值的 **Down-Down `iki_ms > 0`**（相邻两键 `keyDown` 间隔）与 **`dwell_ms > 0`**（单键 `keyDown` 到 `keyUp` 按住时长），天然兼容 **Mixture of Log-Normals（对数正态混合分布）** 建模；当 `dwell_ms > next_iki_ms` 时即自然表达双键叠键（Rollover），彻底避免 Flight-Time 为负的问题。
   - `extractKeystrokeFeatures()` 为每一步抽取物理 ANSI 2D 键盘距离、左右手、Shift 修饰态、词内位置（词首/词中/标点后/段首/退格中）和连续退格计数。
   - `enforceTimingConstraints()` 在保留同修饰态异键 Rollover 的同时，强制对跨大小写修饰切换（如 Shift `8 -> 0`）或同键连击钳制 `dwell_ms <= next_iki_ms - 6`，防止 `modifiers: 8` 串扰后续字符。
   - `RhythmProvider.predictTimings(steps, options)` 采用异步批量预取，在任务起跑前一次性计算全量或按段节奏表，运行时零推理阻塞。默认提供 `HeuristicRhythmProvider` 启发式基线，并保留 `FixedRhythmProvider` / `PlanRhythmProvider` 供确定性回归。

## MV3 ONNX 接入点与外部无扩展 CLI 演进

- **MV3 ONNX 接入点**：后续将新增 `OnnxRhythmProvider implements RhythmProvider`，在 MV3 扩展中通过 Offscreen Document 承载 `onnxruntime-web`（WASM / WebGPU）执行 1M 参数节奏模型推理；若推理加载失败或禁用模型，自动回退至 `HeuristicRhythmProvider` 或 `FixedRhythmProvider`。
- **无扩展 CLI 模式**：核心链路已抽象为 `CdpClient`（`src/debugger.ts`）与 `RunnerHost`（`src/runner.ts`），后续可直接对接 Node/Bun 原生 WebSocket CDP 客户端与 CLI 宿主，脱离扩展外壳运行同一套轨迹编排、节奏调度、批次核对与局部自愈逻辑。

## 跨会话续写与断点续打（Implemented in v0.3.1）

针对「分多天分段写入」与「长时间暂停 / 浏览器重启后从断点续打」场景，已完成两项增强：

1. **草稿与多段队列持久化（`storage.session` → `storage.local`）**：
   - 将侧栏草稿（`PANEL_DRAFT`）与多题/多段队列（`PANEL_QUEUE`，含 `Q1/Q2/...` 文本、题干摘要与完成状态）以及运行时断点元数据（`RUN_CHECKPOINT`）持久化至 `chrome.storage.local`（含 `storage.session` 一次性平滑迁移）。
   - 关闭或重启 Chrome 后完整保留未完成队列与已完成标记，同时保持 100% 本地存储、零云端同步，并在写作页与设置页提供带二次确认的一键清空入口。
2. **跨重启 / 久置一键断点续打**：
   - 预检或「读回题干」时通过 `detectDraftBreakpoint` 将文档光标前已落地正文（`anchor.left`）与当前草稿做前缀重叠及局部 Braille 唯一尾段比对（兼容 Google Docs 智能引号与 Braille NBSP 等价规则，并结合同文档 `RunCheckpoint` 辅助确认），命中后显示断点位置预览并支持一键 `applyBreakpoint`（通过 `sliceDraftAfterFinalChars` 保留未输入部分的 `[[draft: ... => ...]]` 标记，直接更新草稿并保持就绪态续打）。

## 稳定性修复：窗口失焦暂停与恢复检测失败（Fixed in v0.3.1）

**问题现象**：
- 窗口失焦后，有时输入过程中会自动暂停。
- 暂停后点击继续 / 重试经常失败：一方面可能直接无法继续写，另一方面会持续显示检测 / 核对失败；删掉之前内容并刷新 Google Docs 页面重新开始后则恢复正常。

**已落地根因修复与回归测试**：
1. **恢复前自动聚焦独立文档窗口 + 暂停彻底释放调试会话**：新增 `RunnerHost.focusWindow()` 在手动开始 / 继续前自动还原最小化并聚焦独立文档窗口（后台加载恢复不抢焦点，聚焦过渡期抑制 `onFocusChanged` 误中断）；普通暂停时统一调用 `reader.detach()` 释放 CDP 会话，避免跨焦点切换 `Emulation.setFocusEmulationEnabled` 导致的无障碍树缓存失步。
2. **`PageGuard` 瞬态不可见降级与端口重连替换**：在 `src/target.ts` 中仅身份不匹配才抛出 `kind: 'binding'`，将瞬态不可见/未就绪降级为可重试的 `environment`（且拒绝/超时立即清理端口），并在 `src/page.ts` 中支持新守卫连接无缝替换尚未完成断开的旧端口。
3. **保留批内中断自愈与前缀对齐能力**：引入 `PendingBatch.interrupted`，仅在真正的 `binding` 错误、`conversion` 或批外篡改时禁用自愈；失焦/隐藏等瞬态中断后恢复时优先尝试 `tryReconcilePartialPrefix` 对齐已落地前缀，必要时保留单次 `planBatchRecovery` 自愈能力。
4. **Canvas 光标闪烁读回、`canvasPosition` ±2px 容差与一次性焦点/AX 重同步**：修复 `readLiveEditor` 在 `#kix-current-user-cursor-caret` 闪烁暗态（`opacity: 0`）时误报 `canvasCaret` 的问题并兼容多种隐藏坐标写法；通过 `sameCanvasPosition(..., 2)` 容忍同页 ±2px 显隐像素偏差（保持有字符位移时的严格校验）；新增保守的 `DebuggerSession.resyncFocus()` 仅在恢复首次读回遇到焦点/AX `evidence` 失败时触发一次重同步。
