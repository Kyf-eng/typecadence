# 《1M 参数节奏模型（RhythmGPT-1M）架构与接口规格书》

> **文档状态**：只读规格定稿（v1.0）· 基于当前仓库真实源码与抽样实测数据制定  
> **代码基线**：[src/rhythm.ts](src/rhythm.ts)、[src/trajectory.ts](src/trajectory.ts)、[src/runner.ts](src/runner.ts)、[data/event.schema.json](data/event.schema.json)、[data/import_samples.py](data/import_samples.py)、[manifest.json](manifest.json)、[scripts/build.mjs](scripts/build.mjs)  
> **数据实测基线**：`data/samples/*.jsonl`（298 条统一事件）及 `data/_raw/` 原始节选（Aalto 658 行、KLiCKe 作文 3,281 行、KUPA Task1/Task2 各 3,100+ 行）

---

## 零、实测数据画像与关键工程发现（约束后续全部设计）

在进入架构设计前，先列出从本仓库真实源码与数据样本中核实到的 **6 个关键客观事实**，后续所有特征、网络与训练决策均直接锚定这些事实：

1. **物理键空间闭集**：[src/trajectory.ts](src/trajectory.ts#L22) 限定 `PRINTABLE_ASCII`（95 个可打印 ASCII）加 `Enter`/`Backspace`；[keyParameters](src/trajectory.ts#L567-L588) 恰好映射到 **50 个物理 ANSI `code`**，与 [ANSI_KEY_COORDS](src/rhythm.ts#L45-L100)（50 键）及 [ANSI_KEY_HAND](src/rhythm.ts#L102-L155)（50 键）构成严格双射；且 `modifiers` 只取 `0` 或 `8`（Shift）。
2. **Shift 键在数据与推理间的事件粒度差异**：推理侧 `Step` 永不发射独立 `Shift` 步（大写/符号合并为单步 `modifiers: 8`）；而 [data/samples/aalto-136m.jsonl](data/samples/aalto-136m.jsonl#L1-L4)（`SHIFT` 独立行）、[data/samples/kupa-keys.jsonl](data/samples/kupa-keys.jsonl#L3-L13)（`ShiftLeft` 含 6 条 OS `repeat: true`）与 [data/samples/klicke.jsonl](data/samples/klicke.jsonl#L60-L61)（`Shift` 出现 `dwell = 0ms`）均记录独立修饰键事件。**ETL 必须剥离纯修饰键事件，并按前一个非修饰有效键的 `key_down` 计算 `iki_ms`**（例如 `aalto-136m.jsonl#L50-L54` 中 `Space → N` 真实 IKI 为 `2855 - 2671 = 184ms`，而非 `2855 - 2799 = 56ms`）。
3. **125 Hz USB HID 8ms 硬件时钟量化**：实测 `data/_raw/aalto-participant.txt`（658 行）中，`iki % 8 == 0` 占 **83.1%**（510/614），`iki % 8 ∈ {7, 0, 1}` 占 **99.3%**；`dwell % 8 == 0` 占 **82.2%**。这要求损失函数必须包含去量化与 $\sigma_{\min}$ 下界，防止 MDN 塌缩到 8ms 离散栅格上。
4. **同作者跨任务（抄写 vs 创作）的分布迁移特征**：在 `data/_raw/kupa-task1-prefix.csv`（抄写）与 `kupa-task2-prefix.csv`（自由写作）同一参与者上：
   - 运动学中位速度几乎不变：`IKI p50 = 160.0ms → 167.9ms`，`Dwell p50 = 88.1ms → 88.1ms`，叠键率 `15.9% → 17.4%`；
   - **长尾认知停顿剧烈拉长**：`IKI p99` 从 `1,168.2ms` 跃升至 `3,023.0ms`（2.6×），`max` 从 `3.58s` 升至 `12.27s`。而在 `data/_raw/klicke-writing.csv`（3,281 行作文）中，`IKI p50 = 199.0ms`、`p95 = 676.4ms`、`p99 = 4,580.5ms`、`max = 201,273ms`（3.35 分钟离席停顿），而 `Dwell p99 = 240.0ms`（高度收敛）。
5. **高叠键率与双通道相关性**：
   - Aalto 实测叠键率 **66.4%**（408/614，`Dwell p50 = 128ms > IKI p50 = 112ms`），同键步内 `corr(ln iki_t, ln dwell_t) = -0.193`；
   - KLiCKe 作文实测叠键率 **27.5%**（881/3202），`corr(ln iki_t, ln dwell_t) = +0.104`，跨步 `corr(ln iki_t, ln dwell_{t-1}) = +0.202`。
6. **连按退格的“感知加速 + OS 自动重复”两段特征**：`data/_raw/klicke-writing.csv` 中退格连击中位 IKI 呈显著两段衰减：`run=1: 541ms` → `run=2: 230ms` → `run=3: 202ms` → `run=4: 51ms` → `run=5+: 57ms`；且 [data/samples/klicke.jsonl](data/samples/klicke.jsonl#L38-L58) 中连续 7 次退格的第 1 键按住 `501ms` 触发 OS 连发（后续 6 键 `up_{t-1} == down_t`，间隔 `51–53ms`）。同时 [data/samples/kupa-keys.jsonl](data/samples/kupa-keys.jsonl#L51-L54) 出现先松 Shift 再松 `KeyI` 导致 `key_up.key` 由 `"I"` 变为 `"i"`，证明 **ETL 键配对必须严格使用物理键码（`code`/`key_code`），严禁使用字符值 `key`**。

---

## 模块一：TypeScript ↔ Python 特征字节级对齐契约（Feature Parity Contract）

### 1.1 现有 `src/rhythm.ts` 特征逐字段审计

审查 [KeystrokeFeatures](src/rhythm.ts#L17-L33)、[classifyWordPosition](src/rhythm.ts#L165-L174) 与 [extractKeystrokeFeatures](src/rhythm.ts#L176-L212) 的全部 15 个字段：

| 现有字段 | 类型 | 当前范围 / 归一化 | 1M 模型适配评估 | 处理结论 |
| --- | --- | --- | --- | --- |
| `index` | `number` | `[0, N-1]` 未归一化 | 绝对位置无法泛化到长文（训练 256 步，推理可达 5000 步） | **不入模型**；改用 `is_seq_start` + 词内/句内相对位置 |
| `keyCode` | `string` | 50 个 ANSI 键 | 核心特征，需统一词表 ID（含 `<PAD>/<BOS>/<EOS>/<UNK>`） | **保留并编码为 `key_id`** |
| `prevKeyCode` | `string \| null` | 50 键或 `null` | 第 0 层显式双键（Bigram）输入，必要 | **保留并编码为 `prev_key_id`**（`null → <BOS>`） |
| `nextKeyCode` | `string \| null` | 50 键或 `null` | 关键前瞻特征：直接决定当前键 `dwell_t` 是否能与下一键叠键 | **保留并编码为 `next_key_id`**（`null → <EOS>`） |
| `distanceFromPrev` | `number` | `[0, 13.786]` 未归一化 | 必要，但缺少方向分量（行跃迁 vs 同行平移代价不同） | **归一化 `/ 14.0`**，并增补 `dx_from_prev`、`dy_from_prev` |
| `distanceToNext` | `number` | `[0, 13.786]` 未归一化 | 必要，影响当前键的提前抬指规划 | **归一化 `/ 14.0`** |
| `hand` / `prevHand` | `Hand \| null` | 3 值或 `null` | 必要，但缺少 `nextHand` 与 **8 指分配（同指连击 SFB）** | **保留**，新增 `next_hand_id` 及 `finger_id (curr/prev/next)` |
| `sameHandAsPrev` | `boolean` | `{false, true}` | 必要（排除了 `thumb`），但缺少 `same_hand_as_next`、`same_finger_*`、`same_key_*` | **保留**，补全 6 维手/指/同键转移标志 |
| `isShifted` | `boolean` | `{false, true}` | 必要，但缺少 Shift 进入/退出边沿标志（与 `enforceTimingConstraints` 第 233 行对齐） | **保留**，新增 `shift_change_prev`、`shift_change_next` |
| `modifiers` | `number` | `{0, 8}` | 与 `isShifted` **100% 冗余**（[keyParameters](src/trajectory.ts#L568-L587) 仅输出 `0` 或 `8`） | **不入模型**（仅留给 TS `enforceTimingConstraints`） |
| `wordPosition` | `WordPosition` | 7 枚举值 | **存在两处缺陷**：① [src/rhythm.ts#L167](src/rhythm.ts#L167) 将 `enter` 混入 `punctuation`（导致 [src/rhythm.ts#L350](src/rhythm.ts#L350) 被迫特判）；② [src/rhythm.ts#L169-L173](src/rhythm.ts#L169-L173) 分支顺序导致空格后的左引号/左括号被误标为 `word-start`，句号后的右引号或省略号第二点被误标为 `after-punctuation` | **拆解为正交双枚举**：`char_class_id`（9 类，纯由键决定）+ `boundary_id`（8 类，严格决策树） |
| `isTypo` | `boolean` | `step.source === 'typo'` | **严重训练/推理分布错位**：Aalto/KLiCKe 原始日志无编译器 `source` 标签；甚至仓内回归夹具 [PLAN](src/trajectory.ts#L385-L398) 中的 `Tesr` 也未设置 `source: 'typo'` | **废弃原字段入模**；改为双端可由纯按键序列确定性计算的 **`will_be_deleted`** |
| `isCognitivePause` | `boolean` | `step.pauseHint === 'cognitive'` | 同样在真实语料中不存在该私有标记（仅 [src/trajectory.ts#L301](src/trajectory.ts#L301) 宏草稿首退格写入） | **升级为结构化可观测特征 `is_phrase_revision_bs`**（见 1.3 节无泄漏定义） |
| `consecutiveBackspaces` | `number` | `[0, ∞)` 未归一化 | 必要，但缺少退格结束后的恢复首字标志（[src/rhythm.ts#L380-L384](src/rhythm.ts#L380-L384) 依赖此信号） | **对数归一化** `ln(1+min(n,32))/ln(33)`，并新增 `is_post_backspace` |

**现有代码完全缺失、必须补齐的 4 类高价值特征**：
1. **自回归真实时序反馈（4 维）**：`prev_log_iki`、`prev_log_dwell`、`prev_rollover_flag`（$t-2$ 与 $t-1$ 是否叠键）、`ema_log_iki`（短期突发速率指数滑动平均）。
2. **词长与句法负载前瞻（4 维）**：`word_len_norm`、`pos_in_word_norm`、`chars_left_in_word_norm`、`sentence_pos_norm`。
3. **8 指生物力学与物理约束对齐（6 维）**：`finger_id`（左/右 8 指 + 拇指）及 `same_finger_as_prev/next`、`same_key_as_prev/next`、`shift_change_prev/next`（直接镜像 [enforceTimingConstraints](src/rhythm.ts#L233) 的禁叠键条件，使模型从数据中原生习得约束而非仅靠后处理硬截断）。
4. **全局可控条件（2 维）**：`task_mode_id`（`0: copy | 1: compose`）与 `target_log_wpm`（对数速度标尺，在 log-time 空间与 `ln(iki)` 呈严格线性平移关系）。

---

### 1.2 共享静态契约 `models/model_spec.json` 规范

后续 Python ETL 与 TypeScript `OnnxRhythmProvider` **严禁各自硬编码任何词表、坐标、均值、标准差或映射表**，必须共同读取仓库单一真相源 `models/model_spec.json`（由构建脚本打包入 `dist/models/model_spec.json`）。

#### A. 离散词表定义（`cat_ids`: `int64[B, 12]`，单步推理 `[1, 12]`）

1. **物理键词表 `KEY_VOCAB`（词表大小 `V_key = 54`）**：
   - `0`: `<PAD>`
   - `1`: `<BOS>`（用于 `t = 0` 的 `prev_key_id`）
   - `2`: `<EOS>`（用于 `t = N-1` 的 `next_key_id`）
   - `3`: `<UNK>`（ETL 中未识别 OEM 键回退；推理侧 50 键闭集永不触发）
   - `4..53`: 按 [ANSI_KEY_COORDS](src/rhythm.ts#L45-L100) 行优先顺序固定编号：
     - Row 0 (`4..17`): `Backquote, Digit1..Digit0, Minus, Equal, Backspace`
     - Row 1 (`18..30`): `KeyQ..KeyP, BracketLeft, BracketRight, Backslash`
     - Row 2 (`31..42`): `KeyA..KeyL, Semicolon, Quote, Enter`
     - Row 3 (`43..52`): `KeyZ..KeyM, Comma, Period, Slash`
     - Row 4 (`53`): `Space`
2. **手部词表 `HAND_VOCAB`（`V_hand = 4`）**：`0: NONE`（用于 `<PAD>/<BOS>/<EOS>/<UNK>`），`1: left`，`2: right`，`3: thumb`（精确复制 [ANSI_KEY_HAND](src/rhythm.ts#L102-L155)）。
3. **标准 8 指 + 拇指词表 `FINGER_VOCAB`（`V_finger = 10`）**：
   - `0: NONE`
   - `1: L_PINKY` (`Backquote, Digit1, KeyQ, KeyA, KeyZ`)
   - `2: L_RING` (`Digit2, KeyW, KeyS, KeyX`)
   - `3: L_MIDDLE` (`Digit3, KeyE, KeyD, KeyC`)
   - `4: L_INDEX` (`Digit4, Digit5, KeyR, KeyT, KeyF, KeyG, KeyV, KeyB`)
   - `5: THUMB` (`Space`)
   - `6: R_INDEX` (`Digit6, Digit7, KeyY, KeyU, KeyH, KeyJ, KeyN, KeyM`)
   - `7: R_MIDDLE` (`Digit8, KeyI, KeyK, Comma`)
   - `8: R_RING` (`Digit9, KeyO, KeyL, Period`)
   - `9: R_PINKY` (`Digit0, Minus, Equal, Backspace, KeyP, BracketLeft, BracketRight, Backslash, Semicolon, Quote, Enter, Slash`)
4. **字符物理类别 `CHAR_CLASS_VOCAB`（`V_char = 9`，完全由当前键 `(key_id, is_shifted)` 决定，不依赖 `before`）**：
   - `0: PAD_OR_UNK`
   - `1: LOWER_ALPHA`（`KeyA..KeyZ` 且 `is_shifted == 0`）
   - `2: UPPER_ALPHA`（`KeyA..KeyZ` 且 `is_shifted == 1`）
   - `3: DIGIT`（`Digit0..Digit9` 且 `is_shifted == 0`）
   - `4: SPACE`（`Space`）
   - `5: ENTER`（`Enter`）
   - `6: BACKSPACE`（`Backspace`）
   - `7: SENTENCE_PUNCT`（输出字符属于 `{'.', '!', '?', ';', ':'}`）
   - `8: OTHER_PUNCT`（其余全部可打印标点及 shifted 数字 `)!@#$%^&*(`）
5. **文本边界上下文 `BOUNDARY_VOCAB`（`V_bound = 8`，按下列唯一顺序判定，彻底消除 `classifyWordPosition` 原有歧义）**：
   - `0: BACKSPACING` — 若当前步为 `Backspace`
   - `1: NEWLINE` — 否则若当前步为 `Enter`
   - `2: WHITESPACE` — 否则若当前步为 `Space`
   - `3: SEQ_OR_PARA_START` — 否则若 `before == ""` 或 `before.endsWith("\n")`
   - `4: AFTER_SENT_PUNCT` — 否则若 `/[.!?;:]\s*$/` 匹配 `before` 且当前字符不是标点（避免省略号/右引号误触发）
   - `5: AFTER_CLAUSE_PUNCT` — 否则若 `/[,—\-]\s+$/` 匹配 `before` 且当前字符不是标点
   - `6: WORD_START` — 否则若当前字符为 `[a-zA-Z0-9]` 且 `before` 不以 `[a-zA-Z0-9]` 结尾
   - `7: WORD_MIDDLE_OR_PUNCT` — 其余情况（词中字母/数字，或词尾/紧随标点，其具体类别已由 `char_class_id` 无损区隔）
6. **任务模式 `TASK_MODE_VOCAB`（`V_task = 2`）**：
   - `0: copy`（映射自 [data/event.schema.json](data/event.schema.json) 的 `copy`）
   - `1: compose`（映射自 `argument`、`free-writing`、`abstract`）

**`cat_ids` 精确列序（固定 12 列）**：

| 列索引 | 名称 | 词表大小 | 缺失/边界默认值 |
| ---: | --- | ---: | --- |
| 0 | `key_id` | 54 | `3 (<UNK>)` |
| 1 | `prev_key_id` | 54 | `t=0 → 1 (<BOS>)` |
| 2 | `next_key_id` | 54 | `t=N-1 → 2 (<EOS>)` |
| 3 | `hand_id` | 4 | `0 (NONE)` |
| 4 | `prev_hand_id` | 4 | `t=0 → 0 (NONE)` |
| 5 | `next_hand_id` | 4 | `t=N-1 → 0 (NONE)` |
| 6 | `finger_id` | 10 | `0 (NONE)` |
| 7 | `prev_finger_id` | 10 | `t=0 → 0 (NONE)` |
| 8 | `next_finger_id` | 10 | `t=N-1 → 0 (NONE)` |
| 9 | `char_class_id` | 9 | `0` |
| 10 | `boundary_id` | 8 | `3` |
| 11 | `task_mode_id` | 2 | `1 (compose)` |

#### B. 连续与二值特征张量定义（`cont_feats`: `float32[B, 28]`，单步推理 `[1, 28]`）

所有运算在 IEEE-754 `float32` 口径下进行（TypeScript 使用 `Math.fround` 或最后写入 `Float32Array`，Python 使用 `np.float32`），`clamp(v, a, b) = min(max(v, a), b)`：

| 索引 | 名称 | 精确数学公式 | 取值范围 |
| ---: | --- | --- | --- |
| 0 | `dist_from_prev` | `hypot(x_t - x_{t-1}, y_t - y_{t-1}) / 14.0`（`t=0` 或无坐标时 `0.0`） | `[0, 1]` |
| 1 | `dist_to_next` | `hypot(x_{t+1} - x_t, y_{t+1} - y_t) / 14.0`（`t=N-1` 或无坐标时 `0.0`） | `[0, 1]` |
| 2 | `dx_from_prev` | `(x_t - x_{t-1}) / 14.0`（`t=0` 或无坐标时 `0.0`） | `[-1, 1]` |
| 3 | `dy_from_prev` | `(y_t - y_{t-1}) / 4.0`（`t=0` 或无坐标时 `0.0`） | `[-1, 1]` |
| 4 | `key_y_norm` | `(y_t - 2.0) / 2.0`（Home row `y=2 → 0.0`；无坐标 `0.0`） | `[-1, 1]` |
| 5 | `same_hand_as_prev` | `1.0` iff `t > 0 && hand_id ∈ {1,2} && prev_hand_id == hand_id` else `0.0` | `{0, 1}` |
| 6 | `same_hand_as_next` | `1.0` iff `t < N-1 && hand_id ∈ {1,2} && next_hand_id == hand_id` else `0.0` | `{0, 1}` |
| 7 | `same_finger_as_prev` | `1.0` iff `t > 0 && finger_id ∉ {0,5} && prev_finger_id == finger_id` else `0.0` | `{0, 1}` |
| 8 | `same_finger_as_next` | `1.0` iff `t < N-1 && finger_id ∉ {0,5} && next_finger_id == finger_id` else `0.0` | `{0, 1}` |
| 9 | `same_key_as_prev` | `1.0` iff `t > 0 && key_id >= 4 && prev_key_id == key_id` else `0.0` | `{0, 1}` |
| 10 | `same_key_as_next` | `1.0` iff `t < N-1 && key_id >= 4 && next_key_id == key_id` else `0.0` | `{0, 1}` |
| 11 | `is_shifted` | `1.0` iff `(modifiers & 8) != 0` else `0.0` | `{0, 1}` |
| 12 | `shift_change_prev` | `1.0` iff `t > 0 && is_shifted_t != is_shifted_{t-1}` else `0.0` | `{0, 1}` |
| 13 | `shift_change_next` | `1.0` iff `t < N-1 && is_shifted_t != is_shifted_{t+1}` else `0.0` | `{0, 1}` |
| 14 | `word_len_norm` | 若当前为 `[a-zA-Z0-9]`：`ln(1 + min(word_len, 24)) / ln(25)`；否则 `0.0` | `[0, 1]` |
| 15 | `pos_in_word_norm` | 若当前为 `[a-zA-Z0-9]` 且 `word_len > 1`：`pos_in_word / (word_len - 1)`；否则 `0.0` | `[0, 1]` |
| 16 | `chars_left_in_word_norm` | 若当前为 `[a-zA-Z0-9]`：`ln(1 + min(chars_left, 24)) / ln(25)`；否则 `0.0` | `[0, 1]` |
| 17 | `sentence_pos_norm` | `ln(1 + min(chars_since_sent_start, 300)) / ln(301)` | `[0, 1]` |
| 18 | `consec_bs_norm` | `ln(1 + min(consecutive_backspaces, 32)) / ln(33)` | `[0, 1]` |
| 19 | `is_post_backspace` | `1.0` iff `t > 0 && prev_is_bs && !curr_is_bs` else `0.0` | `{0, 1}` |
| 20 | `will_be_deleted` | `1.0` iff 步 `t` 写入的字符在后续 16 步内被栈仿真 `Backspace` 弹出 else `0.0` | `{0, 1}` |
| 21 | `is_phrase_revision_bs` | `1.0` iff `curr_is_bs && consec_bs == 1 && (bs_burst_len >= 4 \|\| deletes_space \|\| pauseHint == 'cognitive')` else `0.0` | `{0, 1}` |
| 22 | `target_log_wpm` | `ln(clamp(target_wpm, 20.0, 180.0) / 60.0)` | `[-1.10, +1.10]` |
| 23 | `is_seq_start` | `1.0` iff `t == 0` else `0.0` | `{0, 1}` |
| 24 | `prev_log_iki` | `t == 0 → 0.0`；否则 `(ln(clamp(iki_{t-1}, 1.0, 30000.0)) - 5.0) / 1.0` | `[-5.0, +5.31]` |
| 25 | `prev_log_dwell` | `t == 0 → 0.0`；否则 `(ln(clamp(dwell_{t-1}, 1.0, 2000.0)) - 4.6) / 0.5` | `[-9.2, +6.0]` |
| 26 | `prev_rollover_flag` | `1.0` iff `t >= 2 && dwell_{t-2} > iki_{t-1}` else `0.0` | `{0, 1}` |
| 27 | `ema_log_iki` | 递推 `ema_t = 0.85 * ema_{t-1} + 0.15 * prev_log_iki_t`；初值 `ema_0 = ln(12000.0 / clamp(target_wpm, 20.0, 180.0)) - 5.0` | `[-3.0, +4.0]` |

### 1.3 跨语料特殊键映射与零漂移验收规则

1. **三语料到 50 ANSI 键的确定性映射（全部写入 `model_spec.json`）**：
   - **Aalto 136M**：优先用 `LETTER`（单字符查 `char_to_physical` 表，`BKSP → Backspace`，`ENTER/RETURN → Enter`）；若缺失则回退 `KEYCODE` 查 `legacy_keycode_to_ansi`（含 Firefox 兼容 `59→Semicolon, 61→Equal, 173→Minus`）；纯修饰键 `SHIFT/CAPS_LOCK/CTRL/ALT/META`（keycodes `16,17,18,20,91,93`）一律剥离。
   - **KLiCKe**：仅保留 `Activity ∈ {'Input', 'Remove/Cut', 'Replace'}` 且非 `click`、非修饰键的行；`DownEvent` 中 `"Space"→Space`、`"Backspace"→Backspace`、`"Enter"→Enter`，其余单字符查 `char_to_physical`（大写/符号自动给出 `is_shifted = 1`）。当光标跳跃（`cursor.start != expected_len` 或出现 `Leftclick` 改变了文本上下文）时，**强制截断并开启新序列段**，确保 `step.before` 重建无漂移。
   - **KUPA-KEYS**：仅保留 `type ∈ {'down', 'up'}`，按物理 `key_code` 配对（修复 [data/samples/kupa-keys.jsonl#L51-L54](data/samples/kupa-keys.jsonl#L51-L54) 中先松 Shift 导致的字符大小写变化）；剥离所有修饰键（含 `ShiftLeft/Right` 的 `is_repeat=True`）；别名表映射 `NumpadEnter → Enter`、`Numpad0..9 → Digit0..9`；导航键（`ArrowLeft/Right`、`Delete`、`Tab`）及 `click` 光标跳转处强制切段。**关键修正**：针对 KUPA 中按住 `Backspace` 触发的 `is_repeat == True`（[data/import_samples.py#L136](data/import_samples.py#L136) 为简化样本跳过了 repeat），全量 ETL 必须为每条 `Backspace` repeat `key_down` 生成独立步，其 `iki = t_k - t_{k-1}`、`dwell = max(15.0, iki - 6.0)`，以与 KLiCKe 连发退格（[data/samples/klicke.jsonl#L40-L58](data/samples/klicke.jsonl#L40-L58)）及 [enforceTimingConstraints](src/rhythm.ts#L233-L238) 保持语义一致。
2. **结构化词界与 `will_be_deleted` 双端统一算法**：
   - `word_len / pos_in_word / chars_left`：对任意 `[a-zA-Z0-9]` 步 `t`，向后扫描 `step.before` 连续 `[a-zA-Z0-9]` 得 `pos_in_word`；向前扫描 `steps[t+1..]` 连续 `[a-zA-Z0-9]`（遇到非字母数字、`Backspace`、`Enter` 或序列尾立即停止）得 `chars_left`；`word_len = pos_in_word + 1 + chars_left`。
   - `will_be_deleted`：维护字符索引栈 `stack`（字符入栈 `t`，`Backspace` 弹栈并标记被弹出的索引 `k` 若 `t - k <= 16` 则 `will_be_deleted[k] = 1`）。同时预扫描每段连续 `Backspace` 的总长度 `bs_burst_len` 及弹出字符是否含空格 `deletes_space`，代入 `is_phrase_revision_bs`。**该算法 100% 仅依赖按键流，零目标时间泄漏，在 [PLAN](src/trajectory.ts#L385-L398)、`compileText`、Aalto、KLiCKe、KUPA 上结果字节级一致。**
3. **跨语言 Golden Parity 单元测试**：ETL Agent 交付时，必须生成 `tests/fixtures/feature_parity_golden.json`（覆盖 [PLAN](src/trajectory.ts#L385-L398) 39 键、`[[draft:...]]` 宏重写、连续 7 次退格、Shift 切换、省略号/引号边界共 5 个用例），CI 中同时由 Python 与 Node/TS 各自独立计算 `(cat_ids, cont_feats)` 并断言 **`cat_ids` 100% 精确相等、`max |cont_feats_py - cont_feats_ts| < 1e-6`**。

---

## 模块二：~1M 参数骨干网络选型与精确参数量核算

### 2.1 三种候选骨干定量对比

结合本项目的双重刚性约束——**训练侧**要在 Colab A100/H100 上高效扫过 Aalto 1.36 亿击键，**推理侧**要在浏览器 `onnxruntime-web` 单线程 WASM 中对 500–2,000 步文本做毫秒～亚秒级按步自回归采样（[src/runner.ts#L388](src/runner.ts#L388) 为起跑前一次性异步预取，不阻塞击键派发）：

| 评估维度 | **Causal Transformer（ALiBi + 静态滑窗 KV-Cache）** | 多层 GRU / LSTM | TCN（膨胀因果卷积） / Mamba（SSM） |
| --- | --- | --- | --- |
| **A100/H100 136M 训练吞吐** | **极高**：全序列 `L=256` 并行 + FlashAttention / SDPA（BF16），~2.5M–4M tok/s，**单 Epoch 仅 ~40–60 秒** | **中低**：原生 cuDNN `nn.GRU` 无 LayerNorm/残差，小隐维 `H=224` 无法吃满 SM（慢 5–10×）；加 LN+残差后失融合退化为 Python 循环（慢 30×+） | TCN 并行快；Mamba 在 `d=128` 下自定义 CUDA `selective_scan` 吞吐无优势且编译依赖重 |
| **长程创作节奏建模（50–256 步）** | **最优**：$O(1)$ 路径直连前 128 步内所有句末停顿、退格犹豫与同词重复；ALiBi 天然支持无限长度外推 | 隐状态指数衰减，超过 ~40 步前的句界停顿模式易遗忘，且重尾 MDN 梯度波动更大 | TCN 感受野死板、无法按语义边界选择性聚焦；Mamba 优势仅在 `L ≥ 2048` 显现 |
| **ONNX Opset 17 & WASM 兼容性** | **极佳**：仅含 `MatMul/Add/Mul/LayerNormalization/Softmax/Sigmoid/Slice/Concat` 全部原生高速算子 | 较好（手动展开 `GRUCell` 兼容性好；原生 `GRU` 算子在部分 WASM 后端反而不如手写 GEMV 快） | **差**：TCN 逐步推理需维护每层不同膨胀率的环形卷积缓存；**Mamba 无法无痛导出标准 ONNX WASM**（缺原生算子、展开图爆炸） |
| **KV-Cache / 状态复杂度** | **极简**：`W=128` 静态定长 KV-Cache（`512 KB` 驻留 L2 Cache）+ ALiBi 常量偏置，**零动态 Shape、零 `pos_id` 溢出**，TS 循环仅 ~25 行 | 最简（`[3, 1, 224]` = 2.7 KB） | TCN 缓存复杂；Mamba 导出困难 |
| **WASM 单线程推理延迟（1,000 步）** | `~2.1M FLOPs/步`，实测预期 `~0.5–0.8 ms/步` → **500 步 ~0.35s，1,500 步 ~1.0s**（仅占 4 分钟打字时长的 <0.4%） | `~0.25–0.45 ms/步` → 1,000 步 ~0.35s | TCN 无缓存不可用（>20s）；Mamba 不可用 |

**唯一明确推荐结论**：采用 **4 层 Pre-LN AdaLN-ALiBi Causal Transformer（命名为 `RhythmGPT-1M`）**。
- **为什么选 ALiBi 而不是 RoPE**：在固定长度 `W = 128` 的滑窗 KV-Cache 推理中，ALiBi 对缓存中第 `0..W-1` 号历史键和当前键的距离永远恒定为 `W, W-1, ..., 1, 0`，因此相对位置偏置是**完全平移不变的静态常量张量 `[1, 4, 1, 129]`**，彻底免除三角函数算子与长文本（>256 步）位置编码外推崩坏问题。
- **为什么加入轻量 AdaLN-FiLM 条件门控**：在每个 Transformer Block 与输出头中用 `(task_mode_id, target_log_wpm)` 生成 `cond_dim = 32` 条件向量调制 `LayerNorm` 的 `(1 + γ, β)`（零初始化，训练初期退化为标准 Pre-LN Transformer），使 **Stage 2 微调时 `copy` 与 `compose` 模式切换极其锐利，且 `target_wpm` 速度控制在每一层都能精确生效而不被残差稀释**。

---

### 2.2 推荐架构精确超参数与逐层参数量核算

| 超参数 | 数值 | 说明 |
| --- | --- | --- |
| 层数 `n_layers` | `4` | 深度足够建模“击键生物力学 → 词块节奏 → 句界认知停顿 → 全局速度校准”四级抽象，且 4 层 KV-Cache 仅 512 KB |
| 隐藏维度 `d_model` | `128` | 32 的整数倍，完美对齐 A100 Tensor Core 与 WASM SIMD128 |
| 注意力头数 `n_heads` | `4`（`head_dim = 32`） | ALiBi 斜率固定为 Press et al. 标准几何序列 $m_h = 2^{-2h} \in \{0.25, 0.0625, 0.015625, 0.00390625\}$，覆盖从局部 4 键（头 1）到长程 128 键（头 4）的多尺度衰减 |
| FFN 结构与宽度 `d_ff` | **SwiGLU**, `d_ff = 384` | `SiLU(x W_gate) ⊙ (x W_up) W_down`，无 bias；`3 × 128 × 384` |
| 条件向量维度 `cond_dim` | `32` | 编码 `E_task(task_mode_id) [16] ⊕ target_log_wpm [1] → 32 → 32` |
| 训练窗口 / 推理滑窗 | `train_seq_len = 256` / `infer_window W = 128` | 训练覆盖多句上下文；推理固定 `W = 128`（约 22–26 个英文词），借助 ALiBi 无损泛化至任意长度文档 |
| Dropout | `0.10`（Stage 1）/ `0.15`（Stage 2） | 仅训练启用，ONNX 导出自动消除 |
| MDN 混合分量数 `K` | `8`（Bivariate，每分量 6 参数 → 输出 `48` 维） | 覆盖快叠键、匀速词中、跨手/同指减速、Shift、词界停顿、句界思考、退格加速、连发退格 |

#### 精确逐层参数量明细表（核验至个位）

| 模块 / 层级 | 张量形状与公式 | 参数量 | 占比 |
| --- | --- | ---: | ---: |
| **1. 离散特征嵌入层** | `E_key(54×32)=1,728`（`curr/prev/next` 共享）+ `E_hand(4×6)=24`（3 位共享）+ `E_finger(10×8)=80`（3 位共享）+ `E_char(9×8)=72` + `E_bound(8×8)=64` | **1,968** | 0.20% |
| **2. 全局条件编码器** | `E_task(2×16)=32` + `Linear(17→32, bias)=576` + `Linear(32→32, bias)=1,056` | **1,664** | 0.17% |
| **3. 输入融合投影 Stem** | 输入拼接 `154 (Embed) + 28 (Cont) = 182`：`Linear(182→128, bias)=23,424` + `LN(128)=256` | **23,680** | 2.42% |
| **4. 单层 Transformer Block** | | *230,400* | *23.50%* |
| ├─ Pre-LN × 2 | `2 × (2 × 128)` | *512* | |
| ├─ AdaLN-FiLM 投影 | `Linear(32→512, bias)`（生成 `γ1,β1,γ2,β2`，零初始化） | *16,896* | |
| ├─ ALiBi Causal MHA | `W_qkv(128×384, no bias)=49,152` + `W_o(128×128, no bias)=16,384` | *65,536* | |
| └─ SwiGLU FFN | `W_gate(128×384) + W_up(128×384) + W_down(384×128)`（no bias） | *147,456* | |
| **4× Transformer Blocks 合计** | `4 × 230,400` | **921,600** | 94.01% |
| **5. Bivariate MDN 输出头** | `Final LN(128)=256` + `Final AdaLN Linear(32→256, bias)=8,448` + `Linear(128→128, bias)=16,512` + `SiLU` + `Linear(128→48, bias)=6,192` | **31,408** | 3.20% |
| **总参数量（精确值）** | — | **980,320** | **100.00%** |
| **FP32 权重体积** | `980,320 × 4 bytes` | **3.74 MiB** | — |

> 总参数量 **`0.9803M`**，严格居中落在 `0.8M ～ 1.2M` 目标区间内。

---

### 2.3 自回归状态回填与 Exposure Bias 缓解机制

1. **推理阶段按步回填协议**：
   - 在 `t = 0` 前，TS 侧一次性预计算所有步的静态特征列 `cat_ids[0..N-1]` 与 `cont_feats[0..N-1, 0..23]`（含 `target_log_wpm`）。
   - 初始化状态：`past_k = zeros([4,1,4,128,32])`，`past_v = zeros([4,1,4,128,32])`，`attn_mask = fill(-1e4, [1,1,1,129])` 且最后一位 `attn_mask[128] = 0.0`（当前步永远可见），`ema = ln(12000 / target_wpm) - 5.0`。
   - 对 `t = 0 .. N-1`：
     1. 填入动态历史列 `cont_feats[t, 24..27]`（`t=0` 时 `24..26` 置 `0.0`，`27` 为 `ema_0`）；
     2. 单次调用 ONNX `runStep` 得 `mdn_params [1, 48]` 与新 `present_k, present_v`；
     3. 用确定性 Mulberry32 PRNG 从 `mdn_params` 采样出 `(iki_t, dwell_t)`；
     4. 回填给下一步：`prev_log_iki = ln(clamp(iki_t,1,30000)) - 5.0`、`prev_log_dwell = (ln(clamp(dwell_t,1,2000)) - 4.6) / 0.5`、`prev_rollover = (t>=1 && dwell_{t-1} > iki_t) ? 1.0 : 0.0`、`ema = 0.85 * ema + 0.15 * prev_log_iki`；
     5. 更新掩码：若 `t < 128`，令 `attn_mask[127 - t] = 0.0`（缓存按左移 1 位推进，最新历史位于索引 `127`）；交换 `past/present` 缓冲区。
2. **训练阶段 Exposure Bias 治理（不牺牲 GPU 并行度）**：
   - **全程防御（Stage 1 & Stage 2）— 历史加噪与随机失活**：
     - 对喂入网络的真实历史 `prev_log_iki` 加高斯噪声 $\mathcal{N}(0, 0.12^2)$，`prev_log_dwell` 加 $\mathcal{N}(0, 0.08^2)$，并由加噪历史重新递推 `ema_log_iki`；
     - 以 `p = 0.15` 按步独立将 `cont_feats[:, 24..26]` 置零（History Dropout），迫使模型绝不退化为“盲目复读上一步耗时”，始终牢记 `target_log_wpm` 与当前词法/物理键上下文。
   - **精细防御（Stage 2 后 30% Epoch）— 两遍并行自条件（Two-Pass Parallel Self-Conditioning）**：
     - Pass 1（`torch.no_grad()`）：用真实历史并行跑完整 batch，并行采样预测值 $(\hat{\text{iki}}_t, \hat{\text{dwell}}_t)$；
     - 以线性递增概率 $p_{\text{ss}}: 0.0 \to 0.35$ 在时间维随机将真实历史替换为 Pass 1 采样历史，重算 `cont_feats[:, 24..27]`；
     - Pass 2（开梯度）：前向传播并相对真实标签计算 NLL。仅增加 ~40% 微调耗时、100% 保持 A100 并行满载，直接教会模型从自身偶发采样波动中自动拉回稳定节奏。

---

## 模块三：概率输出头与损失函数数学规格

### 3.1 双通道相关性建模方案选型

真实数据已明确证明 `iki_ms` 与 `dwell_ms` **既存在跨步耦合，也存在同窗模式耦合**：
- **跨步叠键耦合（Rollover 物理本质）**：叠键发生当且仅当 $\text{dwell}_{t-1} > \text{iki}_t$。因为本模型按步自回归，预测 $\text{iki}_t$ 时 **`dwell_{t-1}` 已通过 `prev_log_dwell` 和 KV-Cache 完整输入给隐藏态 $h_t$**，跨步相关性（KLiCKe 实测 `+0.202`）已由骨干网络直接捕获。
- **同窗模式与步内相关**：实测同一步内 `corr(ln iki_t, ln dwell_t)` 在 Aalto 为 `-0.193`（高速交替连击时 IKI 越短、叠键按压越充分）、在 KLiCKe 为 `+0.104`（犹豫减速时双通道同增）。

对比三种概率头：
1. **两个独立对数正态混合头**：混合分量 $k_I, k_D$ 相互独立采样，容易拼凑出“长认知停顿 IKI + 48ms 连发退格 Dwell”等非物理组合，且丢失步内相关系数 $\rho$。
2. **条件自回归双头**（先采样 `iki_t`，再经第二网络预测 `dwell_t`）：推理时要么每键调用 **2 次 ONNX `session.run()`**（WASM JS↔C++ 跨边界开销直接翻倍），要么把随机采样塞入 ONNX 图（破坏与 TS Mulberry32 `seed` 的可复现契约）。
3. **联合二维对数正态混合头（Bivariate Log-Normal Mixture，$K = 8$）**：**唯一推荐方案**。
   - **单次 ONNX 前向**即可输出全部 `48` 个分布参数；
   - 通过 **共享隐模态 $k \in \{1..8\}$** 实现非线性跨模式耦合（例如某分量专门表征“高速交替叠键”，另一分量表征“句首思考停顿”，再一分量表征“退格连发”），同时分量内通过 $\rho_k$ 精确等价于条件线性自回归 $\ln \text{dwell}_t \mid (\ln \text{iki}_t, k)$，采样仅需 2 行 Cholesky 解析公式。

---

### 3.2 参数化、损失函数与数值稳定性规格

记对数空间目标向量 $\mathbf{y}_t = (y_{I,t}, y_{D,t}) = (\ln \tilde{\text{iki}}_t, \ln \tilde{\text{dwell}}_t)$。MDN 输出头在 **强制 FP32 精度** 下输出 48 维原始 logits，拆分为 $k = 1 \dots 8$ 组的 6 个原始值 $(\ell_k, \hat{\mu}_{I,k}, \hat{\mu}_{D,k}, s_{I,k}, s_{D,k}, r_k)$：

1. **安全参数化（杜绝奇异矩阵与方差塌缩）**：
   $$\pi_k = \frac{\exp(\ell_k)}{\sum_{j=1}^K \exp(\ell_j)}$$
   $$\mu_{I,k} = 5.0 + 4.5 \tanh(\hat{\mu}_{I,k} / 4.5) \in [0.5,\ 9.5] \quad (\approx 1.6\text{ms} \sim 13.4\text{s})$$
   $$\mu_{D,k} = 4.6 + 3.0 \tanh(\hat{\mu}_{D,k} / 3.0) \in [1.6,\ 7.6] \quad (\approx 5\text{ms} \sim 2.0\text{s})$$
   $$\sigma_{I,k} = \sigma_{\min,I} + (\sigma_{\max,I} - \sigma_{\min,I})\cdot \operatorname{sigmoid}(s_{I,k}), \quad \sigma_{\min,I} = 0.05,\ \sigma_{\max,I} = 2.0$$
   $$\sigma_{D,k} = \sigma_{\min,D} + (\sigma_{\max,D} - \sigma_{\min,D})\cdot \operatorname{sigmoid}(s_{D,k}), \quad \sigma_{\min,D} = 0.04,\ \sigma_{\max,D} = 1.2$$
   $$\rho_k = \rho_{\max} \cdot \tanh(r_k), \quad \rho_{\max} = 0.85 \implies 1 - \rho_k^2 \ge 0.2775$$
   - **$\sigma_{\min}$ 的物理依据**：Aalto 125 Hz USB HID 的 8ms 栅格在 100ms 处对应对数步长 $\Delta \ln y \approx 0.08$；锁定 $\sigma_{\min,I} = 0.05, \sigma_{\min,D} = 0.04$ 使高斯半高全宽（FWHM $\approx 2.355\sigma \approx 12\text{ms}$）大于 8ms 采样步距，**从数学上杜绝分量向单个 8ms 刻度尖峰塌缩**。
   - **MDN 偏置初始化（防止初期分量坍缩）**：将 8 个分量的 $\hat{\mu}_{I,k}$ 偏置初始化为均匀覆盖典型击键区间的锚点（对应 `[65, 100, 145, 210, 340, 650, 1500, 4000]` ms），$\hat{\mu}_{D,k}$ 初始化在 `[60..160]` ms，其余偏置置 0。

2. **精确负对数似然损失（FP32 `logsumexp` 实现）**：
   对第 $k$ 个二元高斯分量，定义标准化残差 $z_{I,k} = (y_I - \mu_{I,k}) / \sigma_{I,k}$、$z_{D,k} = (y_D - \mu_{D,k}) / \sigma_{D,k}$，令 $\eta_k = 1 - \rho_k^2 \ge 0.2775$：
   $$\ln \mathcal{N}_2(\mathbf{y}; \boldsymbol{\mu}_k, \boldsymbol{\Sigma}_k) = -\ln(2\pi) - \ln \sigma_{I,k} - \ln \sigma_{D,k} - \frac{1}{2}\ln \eta_k - \frac{z_{I,k}^2 - 2\rho_k z_{I,k} z_{D,k} + z_{D,k}^2}{2 \eta_k}$$
   单步 NLL 与总损失（忽略序列首步 $t = 0$ 的 IKI 或仅在有真实前驱键时监督 `iki_t`，同时用掩码 $m_t \in \{0,1\}$ 排除 `<PAD>`）：
   $$\mathcal{L}_t = -\operatorname{logsumexp}_{k=1}^{K}\Big(\operatorname{log\_softmax}(\boldsymbol{\ell})_k + \ln \mathcal{N}_2(\mathbf{y}_t; \boldsymbol{\mu}_k, \boldsymbol{\Sigma}_k)\Big)$$
   $$\mathcal{L}_{\text{total}} = \frac{\sum_t m_t \mathcal{L}_t}{\sum_t m_t} + \lambda_{\text{ent}} \cdot \operatorname{ReLU}\!\big(H_{\min} - H(\bar{\boldsymbol{\pi}})\big)$$
   其中 $H(\bar{\boldsymbol{\pi}})$ 为当前 batch 平均分量使用率的熵（$\lambda_{\text{ent}} = 0.02, H_{\min} = 1.2$ nats，仅在前 10% 训练步启用以防 8 分量退化为单峰，之后 $\lambda_{\text{ent}} = 0$ 保持严格无偏最大似然）。注：对数空间到毫秒空间的雅可比项 $+y_I + y_D$ 与参数 $\theta$ 无关，优化时省略，离线评估报告原始毫秒密度时补回即可。

3. **0ms 时间戳清洗与均匀去量化（ETL + DataLoader）**：
   - **ETL 硬清洗**：
     - 丢弃 `dwell < 0` 或 `iki < 0` 的损坏记录并切段；
     - 非修饰键若 `dwell == 0`（传感器异常，区别于 [data/samples/klicke.jsonl#L60-L61](data/samples/klicke.jsonl#L60-L61) 已被剥离的 `Shift`）直接丢弃该行并切段；
     - 罕见同时按下导致 `iki == 0` 时钳制为 `1.0ms`（比例 `<0.05%`）；
     - 遇到 `iki > 15,000ms`（离席分心，如 `klicke-writing.csv` 的 201s 停顿）或 `dwell > 1,500ms`（卡键/失焦）时，**切分新序列段**，确保模型不学习非写作离席噪声。
   - **训练期均匀去量化（仅训练集，验证/测试集关闭）**：
     $$\tilde{\text{iki}}_t = \max\!\big(1.0,\ \text{iki}_t + u_1\big),\quad \tilde{\text{dwell}}_t = \max\!\big(1.0,\ \text{dwell}_t + u_2\big),\quad u_1, u_2 \stackrel{\text{i.i.d.}}{\sim} \mathcal{U}(-0.5, +0.5)\text{ ms}$$

---

### 3.3 推理期温度截断采样与上下文护栏算法

杜绝重尾分布偶发采出 60 秒卡死间隔，同时完整保留句首思考与高速叠键表现力：

```text
输入: mdn_params[48], boundary_id, is_phrase_revision_bs, consec_bs, target_wpm, rng (Mulberry32)
超参默认: tau_pi = 0.90 (compose) / 0.85 (copy), tau_sigma = 0.85, p_min = 0.02, z_clip = 2.2, max_pause_ms = 6000

1. 计算缩放分量概率: p_k = softmax(ell_k / tau_pi)
2. 尾部异常分量剪枝 (Min-Prob Pruning):
   - 令 p'_k = p_k if p_k >= p_min else 0.0 (若全为 0 则保留 argmax)
   - 重归一化 p'_k = p'_k / sum(p')
   - 按 p' 采样分量索引 k
3. 截断标准正态采样 (Box-Muller 拒绝采样，最多重试 8 次后 clamp):
   - 采样 z_1, z_2 ~ N_trunc(0, 1; [-z_clip, +z_clip])
4. Cholesky 相关采样:
   - log_iki   = mu_{I,k} + tau_sigma * sigma_{I,k} * z_1
   - log_dwell = mu_{D,k} + tau_sigma * sigma_{D,k} * (rho_k * z_1 + sqrt(1 - rho_k^2) * z_2)
   - iki_raw   = exp(log_iki),   dwell_raw = exp(log_dwell)
5. 上下文物理护栏 (ref_iki = 12000 / target_wpm):
   - dwell_ms = clamp(dwell_raw, 25, 350)
   - 根据上下文选取 iki_cap:
       * consec_bs >= 2                                        → 800 ms
       * boundary_id ∈ {SEQ_OR_PARA_START, AFTER_SENT_PUNCT}
         或 is_phrase_revision_bs == 1                         → max_pause_ms (默认 6000 ms)
       * boundary_id ∈ {AFTER_CLAUSE_PUNCT, WORD_START, NEWLINE}
         或 consec_bs == 1                                     → max(3500, 20 * ref_iki)
       * 其余 (词中 / 空格 / 普通标点)                          → max(1200, 10 * ref_iki)
   - iki_ms = clamp(iki_raw, 20, iki_cap)
6. 全序列生成完毕后，统一通过既有 enforceTimingConstraints(steps, rawTimings) (src/rhythm.ts:216-242)
   执行 Shift 切换与同键防串扰钳制，保证与 Docs 执行器 100% 安全兼容。
```

---

## 模块四：两阶段训练策略与 KUPA-KEYS 评估指标体系

### 4.1 数据集划分与防泄漏铁律

严格落实 [data/README.md](data/README.md#L41) 的作者级隔离原则：

1. **Aalto 136M（Stage 1 预训练主语料）**：
   - 按 `metadata_participants.txt`（[data/_raw/aalto-readme.txt#L72-L76](data/_raw/aalto-readme.txt#L72-L76)）严格过滤 **`KEYBOARD_LAYOUT == 'QWERTY'` 且 `KEYBOARD_TYPE ∈ {'full', 'laptop'}`**（剔除 AZERTY/QWERTZ 与手机触屏键盘，避免破坏 ANSI 物理坐标先验）。
   - 按 `PARTICIPANT_ID` 固定哈希划分：`95% Train / 2.5% Val / 2.5% Test`（约 1.0 亿+ 有效 QWERTY 击键）。
   - 每个 `TEST_SECTION_ID` 句子作为独立序列打包（动态分桶 `L = 128`，零跨句注意力污染），全部标注 `task_mode_id = 0 (copy)`。
2. **KLiCKe（Stage 2 创作迁移微调主语料）**：
   - 纳入 `WritingTask`（标注 `task_mode_id = 1 (compose)`）与配套 `TypingTests/TYPING3_1`（标注 `task_mode_id = 0 (copy)`）；**严格排除 `TYPING1` 交替按键测试**（[data/README.md#L9](data/README.md#L9)）。
   - 按作者 ID 划分 `80% Train / 10% Val / 10% Test`，同一作者的抄写与作文必须落入同一折。长文按 `seq_len = 256, stride = 128` 滑窗切分（光标跳跃与 `>15s` 断层处切段）。
3. **KUPA-KEYS（零样本外部盲测集）**：
   - **全程零训练接触**。按 `KUPA-KEYS-META.csv`（[data/_raw/kupa-DatasetDescription.md#L17](data/_raw/kupa-DatasetDescription.md#L17)）过滤 `layoutnow == 'QWERTY'`，保留同一作者的 `TASK-1 (copy)` 与 `TASK-2 (free-writing)` 对照评估。
4. **Conijn 修订语料（[data/samples/conijn-revisions.jsonl](data/samples/conijn-revisions.jsonl)）**：
   - 仅含宏观修订区间计数，无逐键时序，**不入节奏模型训练**；用于校验轨迹编译器与 KLiCKe ETL 的修订突发长度与即时修订占比是否符合人类作文统计规律。

### 4.2 活跃运动速度（Active Motor WPM）条件化与两阶段迁移协议

**关键技术设计——为何不能用毛 WPM（Gross WPM）做 `target_wpm`**：  
在 `klicke-writing.csv` 中，单次 201s 思考停顿会把毛 WPM 拉低一半，而运动中位 IKI 仍是 `199ms`（60.3 WPM）；在 KUPA 同一作者上，抄写与自由写作的中位 IKI 为 `160.0ms (75.0 WPM)` vs `167.9ms (71.4 WPM)`，几乎恒定。因此训练侧统一计算 **会话级活跃运动速度**：
$$\text{active\_wpm} = \operatorname{clamp}\!\left(\frac{12000.0}{\operatorname{median}\{\text{iki}_t \mid 20 \le \text{iki}_t \le 1000\}},\ 20,\ 180\right)$$
训练时对 $\ln(\text{active\_wpm})$ 施加 $\mathcal{N}(0, 0.05^2)$ 抖动（鼓励平滑插值），并以 `10%` 概率执行条件丢弃（`target_log_wpm = 0.0`）。

| 训练阶段 | 数据配比与规模 | 优化器与学习率策略 | 关键防遗忘 / 对齐机制 |
| --- | --- | --- | --- |
| **Stage 1: 运动学预训练** | 100% Aalto 136M QWERTY（~100M 有效击键，3 Epochs，约 300M tokens） | AdamW（`β=(0.9, 0.95)`, `wd=0.02`, `grad_clip=1.0`）；`B=512, L=128`（65K tok/step）；Cosine LR `1.5e-3 → 5e-5`，5% 线性 Warmup；BF16 + **MDN Head FP32** | 习得全键盘 50×50 双键/三键几何、8 指动力学、Shift 延迟与高速叠键先验；A100 上约 **4–6 分钟** 完成 |
| **Stage 2: 创作节奏微调** | **70% KLiCKe `WritingTask (compose)` + 15% KLiCKe `TYPING3_1 (copy)` + 15% Aalto Replay (`copy`)**，6–8 Epochs（按 KLiCKe Val NLL 早停） | **分层差异学习率**：骨干 & 嵌入 `1.0e-4`（前 20% steps 冻结 `E_key/E_hand/E_finger`），**AdaLN 条件门控 + MDN Head `3.0e-4`**；`B=128, L=256`；Dropout `0.15` | ① **30% 抄写回放**彻底锁死运动学先验、杜绝灾难性遗忘；② **纯无权重 NLL**（严禁按 `iki > 1s` 目标值加权，避免破坏停顿概率校准）；③ 后 30% Epochs 开启 **两遍并行自条件**（$p_{\text{ss}}: 0 \to 0.35$） |

---

### 4.3 离线量化评估指标体系（无需启动浏览器）

在 **KLiCKe Test 折** 与 **KUPA-KEYS（Task 1 Copy + Task 2 Free-Writing）** 上，将真实人类按键轨迹输入 `RhythmGPT-1M`（自由运行自回归 Rollout，条件化于该会话真实 `active_wpm` 与 `task_mode`）和基线 [HeuristicRhythmProvider](src/rhythm.ts#L291-L395)，对比 6 组核心指标：

| 指标维度 | 具体量化指标 | 合格验收阈值（KLiCKe Test & KUPA 外部盲测） |
| --- | --- | --- |
| **1. 似然拟合（Teacher Forcing）** | 分层 NLL：总 NLL、词中 NLL、句界/段首 NLL、退格 NLL，及边际 $\text{NLL}_I / \text{NLL}_D$ | KUPA-KEYS `compose` 总 NLL 显著优于仅 Stage 1 预训练模型（ΔNLL ≥ 0.15 nats）且 `copy` 折 NLL 退化 `< 0.03 nats` |
| **2. 分布保真度（自由 Rollout）** | $\ln(\text{iki})$ 与 $\ln(\text{dwell})$ 的 1D Wasserstein 距离（$W_1$），及 `p10/p50/p90/p95/p99` 对数相对误差 | $W_1(\ln \text{iki}) \le 0.12$，$W_1(\ln \text{dwell}) \le 0.08$，`p95/p99` 误差较 `HeuristicRhythmProvider` 降低 ≥ 50% |
| **3. 生物力学与叠键保真** | ① 合法键对叠键率偏差 $\|\text{ROR}_{\text{gen}} - \text{ROR}_{\text{human}}\|$；② 交替手 vs 同手 vs 同指（SFB）的 IKI 中位比与叠键率分层；③ 约束前非法叠键率（Shift 切换/同键叠键） | $\|\Delta \text{ROR}\| \le 4\%$（绝对百分点）；模型原生非法叠键率 `< 1.5%`；严格满足 $\text{IKI}_{\text{SFB}} > \text{IKI}_{\text{same-hand}} > \text{IKI}_{\text{alt-hand}}$ |
| **4. 认知停顿与节奏惯性** | ① 边界停顿倍率：`p50(after-sent) / p50(word-mid)`、`p50(word-start) / p50(word-mid)`；② 长停顿占比 `P(iki > 1s)`、`P(iki > 2s)` 在 KUPA `task2 vs task1` 上的相对增幅；③ 残差自相关 `ACF@1`、`ACF@3`（[src/rhythm.ts#L388](src/rhythm.ts#L388) 因独立采样此处接近 0） | `task2` 长停顿占比达 `task1` 的 2× 以上（复现 KUPA 实测特征）；`ACF@1(ln iki)` 与人类偏差 `< 0.08` |
| **5. 退格修正动力学** | 连续退格 `run=1, 2, 3, 4+` 的中位 IKI 衰减曲线、斜率 $\ln(\text{iki}_3 / \text{iki}_1)$ 及 `is_post_backspace` 恢复首字停顿 | `run=1` 显著高于词中（≥ 2.2×），`run=1 → 3` 单调加速且与人类中位偏差 `< 25%` |
| **6. 速度可控性（Steering）** | 固定 KUPA 测试集文本，扫频 `targetWpm ∈ {40, 60, 80, 100, 120}`，测量生成序列的活跃运动 WPM 误差与单调性 | 全档位相对误差 $\|\widehat{\text{WPM}}_{\text{active}} - \text{target}\| / \text{target} \le 8\%$，Spearman 相关 $\rho = 1.0$ |

---

## 模块五：ONNX 导出与端侧推理链路设计

### 5.1 PyTorch → ONNX 导出规格（唯一生产制品）

因为推理阶段存在逐键自回归反馈 `(prev_log_iki, prev_log_dwell)`，无法对多步做并行 Prefill，因此**只需导出单一的“单步静态滑窗 KV-Cache 解码图” `models/rhythm-1m.onnx`**（无需拆分 Prefill / Decode 两份模型）：

- **Opset 版本**：**`opset_version = 17`**（原生支持融合 `LayerNormalization`，与 `onnxruntime-web` WASM SIMD 及 `onnxruntime-node` 全版本零兼容雷区；导出后执行 `onnx.checker.check_model` 与 `onnxsim` 常量折叠）。
- **张量契约（100% 静态固定维度，零动态轴）**：
  - **Inputs**：
    - `cat_ids`: `int64[1, 12]`
    - `cont_feats`: `float32[1, 28]`
    - `past_k`: `float32[4, 1, 4, 128, 32]`
    - `past_v`: `float32[4, 1, 4, 128, 32]`
    - `attn_mask`: `float32[1, 1, 1, 129]`（有效槽位 `0.0`，未填充槽位 `-1e4`，末尾索引 `128` 恒为 `0.0`）
  - **Outputs**：
    - `mdn_params`: `float32[1, 48]`（直接输出已施加 $\tanh/\operatorname{sigmoid}$ 参数化后的 `8 × 6` 物理参数 `(log_pi, mu_I, mu_D, sigma_I, sigma_D, rho)`，减少 TS 侧重复公式且免除漂移）
    - `present_k`: `float32[4, 1, 4, 128, 32]`（图内执行 `Concat(past_k[:, :, :, 1:, :], k_t, axis=3)`）
    - `present_v`: `float32[4, 1, 4, 128, 32]`（图内执行 `Concat(past_v[:, :, :, 1:, :], v_t, axis=3)`）
- **精度决策：纯 FP32（严禁 INT8，不推荐 FP16）**：
  - FP32 全模型仅 **3.74 MiB**（压缩入扩展包 ~3.1 MiB），完全适合离线内置分发；
  - `onnxruntime-web` WASM CPU 无原生 FP16 计算指令，FP16 权重在运行期反会引入 `Cast(FP16→FP32)` 开销；
  - INT8 量化会直接污染对数空间的 MDN 参数 $(\mu, \sigma, \rho)$（对数域 `0.05` 量化误差即造成 `5%` WPM 系统偏移），且对 `B=1, d=128` 极小向量矩阵乘（GEMV）无显著加速。
- **导出数值对齐验收**：在 PyTorch 中构造随机 256 步序列，比较“训练期全序列并行前向第 128..255 步输出”与“滑窗 `W=128` 截断掩码等价 ONNX 单步循环输出”，断言 **`max |mdn_pt - mdn_onnx| < 1e-4`**。

---

### 5.2 MV3 扩展与外部 Node/Bun CLI 统一端侧加载架构

基于当前 [RhythmProvider](src/rhythm.ts#L40-L43) 异步接口与 [TypingRun](src/runner.ts#L387-L390) 启动前预取机制，设计“**一套纯 TS 核心 + 两个 20 行运行时适配器**”的最小架构：

```text
                      ┌──────────────────────────────────────────┐
                      │  models/rhythm-1m.onnx (3.74 MiB FP32)   │
                      │  models/model_spec.json (单一真相源)      │
                      └───────────────────┬──────────────────────┘
                                          │ 同一模型 & 特征契约
                      ┌───────────────────▼──────────────────────┐
                      │     src/rhythm-onnx-core.ts (纯 TS)       │
                      │ · 特征提取(cat_ids[12], cont_feats[28])   │
                      │ · 静态 KV-Cache 乒乓步进循环              │
                      │ · Mulberry32 截断二元采样 + 护栏          │
                      │ · enforceTimingConstraints 最终安全钳制   │
                      └──────────┬───────────────────┬───────────┘
                                 │                   │
       ┌─────────────────────────▼───────┐   ┌───────▼─────────────────────────┐
       │   MV3 Extension (Chrome >=118)  │   │   外部无扩展 Node / Bun CLI      │
       ├─────────────────────────────────┤   ├─────────────────────────────────┤
       │ Service Worker (background.ts)  │   │ NodeOnnxRhythmProvider          │
       │  └─ OffscreenOnnxRhythmProvider │   │  └─ onnxruntime-node (C++ CPU)  │
       │       │ chrome.runtime.sendMsg  │   │     (1,000 步 ~80–150 ms)       │
       │       ▼                         │   │     直接注入 TypingRun({rhythm}) │
       │ Offscreen Doc (offscreen.html)  │   └─────────────────────────────────┘
       │  └─ Dedicated Web Worker        │
       │      └─ onnxruntime-web (WASM   │
       │         SIMD, numThreads = 1,   │
       │         本地 dist/ort/*.wasm)   │
       │  (异常/超时 10s 自动降级至       │
       │   HeuristicRhythmProvider)      │
       └─────────────────────────────────┘
```

**MV3 必须同步补齐的三项真实构建与清单约束**（对照当前 [manifest.json](manifest.json) 与 [scripts/build.mjs](scripts/build.mjs)）：
1. **[manifest.json](manifest.json#L7)**：
   - `permissions` 增加 `"offscreen"`（以调用 `chrome.offscreen.createDocument({ url: 'offscreen.html', reasons: ['WORKERS'], justification: 'Run local ONNX rhythm inference' })`，`minimum_chrome_version: "118"` 已完全支持 `WORKERS` 原因）；
   - 新增 `"content_security_policy": { "extension_pages": "script-src 'self' 'wasm-unsafe-eval'; object-src 'self';" }`（否则 MV3 默认 CSP 会直接阻断 `WebAssembly.compile`）；
   - `ort.env.wasm.numThreads = 1`（单线程 WASM SIMD，规避 `SharedArrayBuffer` 所需的 COOP/COEP 跨源隔离头限制）且 `ort.env.wasm.wasmPaths = chrome.runtime.getURL('ort/')`（100% 本地离线加载，符合 MV3 禁止远程脚本要求）。
2. **[scripts/build.mjs](scripts/build.mjs#L10-L24)**：
   - `entryPoints` 新增 `src/offscreen.ts` 与 `src/rhythm-worker.ts`；
   - 静态复制步骤新增拷贝 `src/offscreen.html`、`models/rhythm-1m.onnx`、`models/model_spec.json` 及 `node_modules/onnxruntime-web/dist/ort-wasm-simd-threaded.{wasm,mjs}` 到 `dist/`。
3. **`RhythmPredictOptions` 向后兼容扩展（[src/rhythm.ts#L35-L38](src/rhythm.ts#L35-L38)）**：
   - 仅增补可选字段 `taskMode?: 'copy' | 'compose'`、`temperaturePi?: number`、`temperatureSigma?: number`、`maxPauseMs?: number`，保持现有 `FixedRhythmProvider`、`PlanRhythmProvider`、`HeuristicRhythmProvider` 与所有既有单元测试零破坏。

---

## 路线图：三步分阶段执行节奏

### 第 1 步（本地执行，无需 GPU / 无需下载全量语料）：工程骨架 + 全链路冒烟测试
1. **双端特征字节对齐（阶段 A）**：落地 `models/model_spec.json`、`ml/features.py`、`src/rhythm-features.ts`，跑通 Python ↔ Node/TS 黄金用例单测（`cat_ids` 精确一致、`cont_feats` 误差 `< 1e-6`）。
2. **ETL + 模型 + 训练/导出/评估脚本（阶段 B/C/D 代码）**：实现 `ml/etl/{common,build_aalto,build_klicke,build_kupa}.py`、`ml/model.py`（硬断言 `980,320` 参数）、`ml/loss.py`、`ml/sampler.py`、`ml/train.py`、`ml/eval_benchmark.py`、`ml/export_onnx.py` 与 Colab 启动入口，以及纯 TS 核心 `src/rhythm-onnx-core.ts`。
3. **本地真实样本端到端冒烟（Smoke Test）**：用仓库现有 `data/_raw/` 小样本跑通 `ETL → 本地 CPU 训练数步 → 导出临时 opset 17 ONNX → PyTorch vs ONNX 256 步数值对齐 (< 1e-4) → TS 核心加载推理`。

### 第 2 步（Colab A100/H100 云端）：全量数据 ETL + 两阶段正式训练 + 盲测验收
1. 拉取全量 **Aalto 136M**、**KLiCKe**、**KUPA-KEYS** 并跑全量 ETL。
2. **Stage 1**（Aalto 136M 运动学预训练）→ **Stage 2**（KLiCKe 70/15/15 混合回放微调）。
3. 跑 `ml/eval_benchmark.py` 验收 KLiCKe Test 与 KUPA-KEYS 全部 6 组指标；导出正式版 `models/rhythm-1m.onnx`（3.74 MiB）拉回本地。

### 第 3 步（回到本地仓库）：接入 MV3 扩展 & 实机 Google Docs 验收
1. 实现 `src/offscreen.ts`、`src/offscreen.html`、`src/rhythm-worker.ts` 与 `OffscreenOnnxRhythmProvider`（含失败自动回退 `HeuristicRhythmProvider`）。
2. 更新 `manifest.json`（`"offscreen"` 权限 + `wasm-unsafe-eval` CSP）与 `scripts/build.mjs`（打包 `dist/ort/` 与 `dist/models/`）。
3. 跑 `npm test` + `npm run build` + Google Docs 真机打字体感验收。

---

## 附录：待后续 ETL & 训练 Agent 执行的文件与任务清单

以下清单按依赖顺序排列，可直接移交后续工程 Agent 逐项施工验收：

### 阶段 A：共享契约与特征字节级对齐（Python ↔ TS）
1. **新建 `models/model_spec.json`**
   - 固化 54 键词表、`ANSI_KEY_COORDS`（与 [src/rhythm.ts#L45-L100](src/rhythm.ts#L45-L100) 一致）、`ANSI_KEY_HAND`、`ANSI_KEY_FINGER`、`char_to_physical`、`legacy_keycode_to_ansi`、`kupa_alias_to_ansi`、12 列 `cat_ids` 与 28 列 `cont_feats` 归一化常数。
2. **新建 `ml/features.py` 与 `src/rhythm-features.ts`**
   - 严格按模块一公式，均从 `models/model_spec.json` 读取映射与常数，实现 `(cat_ids, cont_feats)` 提取及 `will_be_deleted / is_phrase_revision_bs / boundary_id / char_class_id`。
3. **新建 `tests/fixtures/feature_parity_golden.json` 及双端对齐测试 `tests/feature-parity.test.mjs` / `ml/tests/test_feature_parity.py`**
   - 覆盖 `PLAN` 39 键、`[[draft:...]]`、7 连退格、Shift 切换、省略号/引号 5 组用例，断言 `cat_ids` 精确相等、`cont_feats` 最大误差 `< 1e-6`。

### 阶段 B：全量数据 ETL 与分片存储
4. **新建 `ml/etl/common.py`**
   - 实现物理键配对、纯修饰键剥离、KUPA `Backspace` `is_repeat` 步重构、光标跳跃/`>15s` IKI/`>1.5s` Dwell 切段、会话级 `active_wpm` 计算、Parquet/NPZ 分片写出与固定作者级哈希划分（保存 `splits.json`）。
5. **新建 `ml/etl/build_aalto.py`、`ml/etl/build_klicke.py`、`ml/etl/build_kupa.py`**
   - Aalto 过滤 `QWERTY + full/laptop`；KLiCKe 分离 `WritingTask (compose)` 与 `TYPING3_1 (copy)` 且排除 `TYPING1`；KUPA 过滤 `layoutnow == 'QWERTY'` 且严格锁为外部盲测集。
   - **验收**：对每个数据集输出清洗报告（剔除率、叠键率、IKI/Dwell 分位数、退格连击曲线），并与本文第零节实测基线交叉核对。

### 阶段 C：模型实现、两阶段训练与离线基准评估
6. **新建 `ml/model.py`**
   - 实现 `RhythmGPT1M`（支持 `forward_train(cat_ids, cont_feats)` 全序列并行与 `forward_step(cat_ids, cont_feats, past_k, past_v, attn_mask)` 单步静态滑窗推理两种入口），附参数量断言 `assert sum(p.numel() for p in model.parameters()) == 980_320`。
7. **新建 `ml/loss.py` 与 `ml/sampler.py`**
   - 实现 FP32 Bivariate Log-Normal Mixture NLL（`logsumexp` + $\sigma_{\min}$ + $\rho_{\max}=0.85$ + 初期分量熵正则）与训练期 $\mathcal{U}(-0.5,+0.5)$ ms 去量化；实现模块 3.3 截断采样器。
8. **新建 `ml/train.py`（支持 Colab A100/H100 BF16 + `torch.compile`）**
   - 实现 Stage 1（Aalto 136M 预训练，历史加噪 + History Dropout）与 Stage 2（70/15/15 混合回放 + 分层学习率 + 后 30% Epochs 两遍并行自条件）。
9. **新建 `ml/eval_benchmark.py`**
   - 在 KLiCKe Test 与 KUPA-KEYS（Task 1 & 2）上自动运行 Human vs `RhythmGPT-1M` vs `HeuristicRhythmProvider`（通过 Node 子进程或同口径移植调用），输出模块 4.3 全部 6 组指标的 Markdown + JSON 评测报表。

### 阶段 D：ONNX 导出与端侧推理集成（MV3 + Node CLI）
10. **新建 `ml/export_onnx.py`**
    - 导出 `opset=17` 静态单步 FP32 模型 `models/rhythm-1m.onnx`（经 `onnxsim` 简化），执行 256 步 PyTorch vs `onnxruntime` 数值对齐校验（`max_abs_diff < 1e-4`）并记录单步 CPU 延迟基准。
11. **新建 `src/rhythm-onnx-core.ts`、`src/offscreen.ts`、`src/offscreen.html`、`src/rhythm-worker.ts` 及 `src/rhythm-onnx-node.ts`**
    - 扩展 `src/rhythm.ts` 的 `RhythmPredictOptions` 并新增 `OffscreenOnnxRhythmProvider`（含失败/超时自动降级 `HeuristicRhythmProvider`）。
12. **更新 `manifest.json`、`package.json`、`scripts/build.mjs` 与回归测试**
    - 增加 `"offscreen"` 权限、`wasm-unsafe-eval` CSP、`onnxruntime-web` 依赖与 `dist/ort/` + `dist/models/` 打包规则；补齐 `tests/rhythm-onnx.test.mjs` 验证 Node 侧加载 `models/rhythm-1m.onnx` 确定性复现（同 `seed` 字节一致）且 100% 通过 `enforceTimingConstraints` 与 `verifyFinalConservation`。
