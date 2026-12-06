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
