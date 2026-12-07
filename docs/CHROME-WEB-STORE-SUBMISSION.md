# Chrome Web Store & Microsoft Edge Add-ons 上架提交材料

本文档包含 **TypeCadence v0.3.1** 上架 **Chrome Web Store** 与 **Microsoft Edge Add-ons** 所需的全部英文审核答复模板、双语元数据、隐私表填写清单与 45 秒审核演示视频分镜脚本。

> **Chrome Web Store 商店地址**：https://chromewebstore.google.com/detail/typecadence/ojcfhiapjnpgaimohpgeaeabmpopkode  
> **提审包装包位置**：运行 `npm run package` 后直接上传 `release/typecadence-v0.3.1-chrome-mv3.zip`（ZIP 根目录直接为 `manifest.json`）。

---

## 1. 商店元数据（中英双语 / Bilingual Store Metadata）

### 扩展名称（Extension Name）
```text
TypeCadence
```

### 一句话简介（Summary，Chrome Web Store 限制 <= 132 字符）
- **English (113 chars)**:
```text
Local 1M neural typing rhythm modeling and step-verified text playback inside Google Docs. 100% offline & private.
```
- **中文（53 字）**：
```text
基于端侧 1M 神经节奏模型的 Google Docs 逐键回放与多题输入辅助工具，100% 本地离线运行。
```

### 详细描述（Description — 中性技术研究与回放定位）
- **English**:
```text
TypeCadence is a 100% local, open-source Chrome extension for neural typing rhythm modeling and step-verified text playback inside Google Docs.

KEY CAPABILITIES
• On-Device 1M Neural Rhythm Engine (RhythmGPT-1M): Runs locally inside an Offscreen Web Worker via ONNX Runtime Web (WASM SIMD). Models realistic inter-key intervals, key dwell durations, rollover overlap, punctuation pauses, and optional self-corrections across configurable target speeds (40–120 WPM) and Compose/Copy modes, with automatic fallback to a rule-based heuristic provider.
• Paper & Ink Side Panel: Clean, distraction-free editor supporting light and dark system themes, inline [[draft: old => new]] revision markup preview, real-time word/duration estimation, and cursor anchor context display.
• Multi-Prompt Document Compatibility & Queue Mode: Reads nearby prompt context above the active caret without blocking documents that contain headings, bullet/numbered lists, or reference links outside the active paragraph. Supports splitting multi-part drafts with `---` into sequential Q1/Q2/Q3 queue cards while reusing a single standalone document window.
• Step-Verified Playback & Protection: Temporarily isolates the target document tab during playback, blocks accidental pointer interference, handles brief document loading states, and verifies every keystroke batch against Chrome's local accessibility tree.

PRIVACY BY DESIGN
• 100% local inference — zero remote servers, zero analytics, zero telemetry, and zero document uploads.
• All drafts, multi-question queues, pause checkpoints, and preferences stay strictly inside Chrome's local storage on your device (zero cloud sync, with one-click clearing).
```

- **中文**：
```text
TypeCadence 是一款 100% 本地运行、完全开源的 Chrome 扩展，用于在 Google Docs 中执行端侧神经打字节奏建模与逐键回放核对。

核心功能
• 端侧 1M 神经节奏引擎（RhythmGPT-1M）：通过 Offscreen Document 与专用 Web Worker 在本地运行 ONNX WASM 模型，生成自然连贯的键间间隔、按键停留时长、叠键与标点停顿，支持 40–120 WPM 目标速度与「自由写作 / 抄写对照」双模式调节，并在超时或异常时自动降级为启发式规则引擎。
• 纸墨编辑风侧栏：自适应浅色纸白与深色炭墨主题，支持 [[draft: 草稿 => 终稿]] 改写预览、实时字数与耗时估算，以及插入点上下文定位条。
• 文档已有题干兼容与多题队列：兼容正文上方已有的标题、编号/项目符号列表和参考超链接；支持「读回题干」定位上下文，并支持按 `---` 拆分为多题队列连续回放。
• 逐键核对与防误触：任务启动后在独立窗口隔离目标标签页并校验本地无障碍正文读回，可随时暂停、继续、停止并移回原窗口。

隐私保护
• 100% 本地推理，无任何远程 API 请求、无遥测埋点、不上传任何文档正文。
```

### 分类建议（Category）
- **Productivity**（生产力工具）或 **Developer Tools**

---

## 2. 权限逐项英文审核答复（Permission Justifications — 直接复制填入 Chrome Web Store 审核表单）

### Single Purpose Description（单一用途说明）
```text
TypeCadence models human-like typing cadence locally using an on-device ONNX neural model and dispatches step-verified keyboard playback into the user's active Google Docs editor from the Chrome side panel.
```

### 1) `debugger`
```text
Required for two technical constraints in Google Docs' Canvas-based editor:
1. Google Docs' Canvas text engine ignores synthetic DOM KeyboardEvents (`isTrusted: false`); dispatching authentic keystrokes requires Chrome DevTools Protocol (`Input.dispatchKeyEvent`).
2. Because Google Docs renders text onto an HTML5 `<canvas>`, the extension must inspect Chrome's local Accessibility Tree (`Accessibility.getPartialAXTree`) to verify the insertion point before starting and confirm that each dispatched keystroke landed accurately without corruption.

Lifecycle safeguard: `chrome.debugger` NEVER attaches automatically in the background. It attaches only when the user explicitly clicks "Check", "Read Prompt", or "Start" in the side panel, and immediately calls `chrome.debugger.detach()` as soon as context reading finishes, playback completes, or the user pauses/stops.
```

### 2) `offscreen`
```text
Used to host a dedicated Module Web Worker (`offscreen.html` -> `rhythm-worker.js`) that runs local `onnxruntime-web` WASM SIMD inference on the bundled 3.79 MiB `models/rhythm-1m.onnx` model. MV3 Service Workers cannot safely sustain WebAssembly threads/workers across long-lived sessions, so an Offscreen Document with reason `WORKERS` is required to keep inference 100% local without freezing the UI.
```

### 3) `sidePanel`
```text
Provides the primary user interface (`sidepanel.html`), allowing the user to compose/split multi-item drafts, preview cursor context from the active Google Docs tab, configure local typing cadence settings (target WPM, engine, revision intensity), and monitor real-time keystroke verification progress alongside their document.
```

### 4) `storage`
```text
Used strictly on-device (`chrome.storage.local` and `chrome.storage.session`) to persist user preferences (rhythm engine selection, target WPM, task mode, revision intensity, pause-on-blur toggle, and Docs preferences confirmation), local drafts, multi-question queue cards, and pause checkpoints across browser restarts, while holding transient run state during the active browser session. No data leaves the browser or syncs to the cloud.
```

### 5) `scripting`
```text
Used exclusively as a fallback to inject `page.js` into an already-open Google Docs tab (`documentIds: [frame.documentId]`) if the user installed or reloaded the extension while the Google Docs tab was already open, ensuring page-visibility and document-tab identity checks respond reliably.
```

### 6) `webNavigation`
```text
Used to bind strictly to the active top-level frame (`frameId === 0`) and its Chrome `documentId` on `https://docs.google.com/document/*`. If a user navigates, reloads, or switches Google Docs internal document tabs mid-playback, `webNavigation` events immediately pause dispatching so keystrokes never reach an unintended page.
```

### 7) Host Permission (`https://docs.google.com/document/*`)
```text
Restricts the extension exclusively to Google Docs document editing URLs (`/document/d/*/edit`). TypeCadence does not request `<all_urls>` or access any other website.
```

### Remote Code Declaration（远程代码声明）
- 选择 **「No, I am not using Remote code」**。全部 JS、WASM（`ort/ort-wasm-simd-threaded.wasm`）与 ONNX 权重（`models/rhythm-1m.onnx`）均打包在本地 ZIP 中，`content_security_policy` 严格限定为 `script-src 'self' 'wasm-unsafe-eval'; object-src 'self';`。

---

## 3. 隐私声明表（Privacy Practices Tab）勾选清单

1. **Privacy Policy URL**：托管到 GitHub 后填写 `PRIVACY.md` 的公开页面链接，例如：
   `https://github.com/Kyf-eng/typecadence/blob/main/PRIVACY.md`
2. **Data Usage（用户数据收集勾选）**：
   - 全部数据类别（Personally identifiable info, Health, Financial, Authentication, Personal communications, Location, Web history, User activity, Website content）：**全部不勾选（Do NOT collect）**。
3. **三项合规声明勾选（全部勾选确认）**：
   - `[x]` I do not sell or transfer user data to third parties, outside of the approved use cases.
   - `[x]` I do not use or transfer user data for purposes that are unrelated to my item's single purpose.
   - `[x]` I do not use or transfer user data to determine creditworthiness or for lending purposes.

---

## 4. 45 秒审核演示视频分镜脚本（YouTube Unlisted）

> Chrome Web Store 对申请 `debugger` 权限的扩展**强烈建议提供一段简短的 Unlisted 演示视频链接**，直观证明该权限仅在用户主动操作下触发且立即释放。

| 时间 | 画面内容 | 重点说明（字幕或英文旁白） |
| --- | --- | --- |
| `0:00–0:08` | 打开 Chrome 扩展管理页展示已安装 **TypeCadence** 图标，切到一个空白测试用 Google Docs（已开启「工具 → 无障碍设置 → 屏幕阅读器支持」），点击工具栏图标打开右侧 **TypeCadence** 侧栏。 | "TypeCadence opens in Chrome Side Panel alongside a test Google Doc." |
| `0:08–0:16` | 在侧栏粘贴 1–2 句英文测试文本（可含 `[[draft: old => new]]`），勾选 Docs 偏好确认条，点击 Docs 正文空白行放置光标，点击侧栏 **「读回题干」** 或 **「检查光标位置」**。 | "When the user clicks Check, `chrome.debugger` briefly inspects the active editor and immediately detaches." |
| `0:16–0:26` | 顶部出现「可以开始」，点击 **「开始写入」**；演示标签页移入独立窗口，顶部出现 Chrome「TypeCadence started debugging this browser」黄色提示条，逐键自然写入并显示实时进度条。 | "Clicking Start attaches the debugger with visible Chrome notice and runs local ONNX cadence playback." |
| `0:26–0:35` | 点击 **「暂停」** 或 **「停止」**，展示黄色调试提示条**立即消失**（或完成后自动消失）。 | "Pausing, stopping, or completing playback immediately detaches the debugger session." |
| `0:35–0:45` | 点击 **「移回原窗口」** 恢复标签页位置，切到「设置」页展示 `RhythmGPT-1M 本地 AI` 与目标速度调节。 | "All inference runs locally in WASM with zero network traffic." |

---

## 5. Microsoft Edge Add-ons 同步提审提示

- **免费注册**：Microsoft Partner Center 的 Edge Add-ons 开发者账号**无需支付 $5 注册费**（Chrome Web Store 需一次性 $5 美元开发者注册费）。
- **直接复用同一产物**：`release/typecadence-v0.3.1-chrome-mv3.zip` 可**原封不动**直接上传至 Edge Add-ons（Manifest V3 + `sidePanel` + `offscreen` + `debugger` 在 Edge Chromium 内核上完全兼容）。
- **审核说明**：可直接复用本文档第 1–4 节的英文介绍、权限答复模板与同一段 YouTube Unlisted 演示视频。
