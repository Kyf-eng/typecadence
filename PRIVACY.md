# Privacy Policy / 隐私政策

Last Updated: December 7, 2026

## English

**TypeCadence** ("the Extension") is an open-source, 100% local Chrome Extension for neural typing rhythm modeling and verified keystroke playback in Google Docs.

### 1. Data Collection & Transmission
- **Zero Data Collection**: TypeCadence does **not** collect, store, transmit, sell, or share any personal data, Google account information, browsing history, or document contents with the developer or any third party.
- **Zero External Network Calls**: All ONNX neural model inference (`models/rhythm-1m.onnx` via local `onnxruntime-web` WASM inside an Offscreen Web Worker) runs strictly inside your own browser. The extension makes **no** analytics, telemetry, remote script, or external API requests.

### 2. Local Browser Storage
TypeCadence uses Chrome's built-in local storage APIs solely on your device:
- `chrome.storage.local`: Saves your preferred rhythm engine (`onnx` / `heuristic`), target WPM, task mode, revision intensity, pause-on-blur toggle, and Docs preferences confirmation checkbox, as well as your local draft text, multi-question queue cards, and pause checkpoint metadata so work survives browser restarts (zero cloud sync; one-click clear is available in the side panel).
- `chrome.storage.session`: Temporarily holds transient task run status and standalone window return metadata while your browser session is open. It is cleared automatically when the browser session closes.

### 3. Permissions & Google Docs Access
- **Host Permission (`https://docs.google.com/document/*`)**: Limits extension activation strictly to Google Docs editor pages.
- **`debugger` Permission**: Used only after you explicitly click **Check**, **Read Prompt**, or **Start** in the side panel, so the extension can dispatch real `Input.dispatchKeyEvent` keystrokes and verify inserted text via Chrome's local `Accessibility.getPartialAXTree` on the active Docs editor. The debugger session detaches immediately when a check completes, when typing finishes, or whenever you pause or stop.

### 4. Contact
Questions or issues may be reported through the project's GitHub Issues page.

---

## 中文

**TypeCadence**（以下简称“本扩展”）是一款开源、100% 本地运行的 Chrome 扩展，用于在 Google Docs 中进行端侧神经打字节奏建模与逐键回放核对。

### 1. 数据收集与传输
- **零数据收集**：本扩展**不会**收集、上传、出售或向开发者及任何第三方传输您的个人数据、Google 账号信息、浏览记录或文档正文内容。
- **零外部网络请求**：1M 参数的 ONNX 节奏模型（`models/rhythm-1m.onnx` + 本地 `onnxruntime-web` WASM）完全在您本机浏览器的 Offscreen Web Worker 中运行。扩展不包含任何遥测统计、外部字体/CDN 脚本或远程 API 调用。

### 2. 浏览器本地存储
本扩展仅在您的本地设备使用 Chrome 内置存储：
- `chrome.storage.local`：保存您的节奏引擎偏好（ONNX / 启发式规则）、目标 WPM、节奏模式、修订强度、失焦暂停开关、Docs 偏好确认状态，以及您的本地草稿文本、多题队列卡片与断点续打元数据，便于关闭或重启浏览器后继续编辑（零云端同步，且可在侧栏一键清空）。
- `chrome.storage.session`：在当前浏览器会话期间暂存任务运行状态与独立窗口移回记录，关闭浏览器会话后自动清除。

### 3. 权限与 Google Docs 访问范围
- **主机权限（`https://docs.google.com/document/*`）**：仅限在 Google Docs 文档编辑页生效，不访问其他任何网站。
- **`debugger` 权限**：仅在您主动点击侧栏中的「检查光标位置」「读回题干」或「开始写入」时短暂连接当前活跃的 Google Docs 标签页，用于派发真实按键事件并通过本地 `Accessibility.getPartialAXTree` 核对落盘结果；检查结束、任务完成、暂停或停止后会**立即分离**调试器连接。
