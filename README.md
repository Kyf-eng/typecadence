# TypeCadence

[![Chrome Web Store](https://img.shields.io/badge/Chrome%20Web%20Store-TypeCadence-4285F4?logo=googlechrome&logoColor=white)](https://chromewebstore.google.com/detail/typecadence/ojcfhiapjnpgaimohpgeaeabmpopkode) [![Hugging Face Model](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-RhythmGPT--1M-FFD21E?logoColor=black)](https://huggingface.co/kyf-eng/RhythmGPT-1M)

**Local Neural Typing Rhythm for Google Docs** · 基于端侧 1M 神经节奏模型的 Google Docs 逐键回放与多题写作辅助扩展（Chrome MV3）。

> **100% Local & Private**：全部模型推理（`RhythmGPT-1M` ONNX + 本地 WASM SIMD）在浏览器本地完成，零外部 API 请求、零数据上传、零遥测埋点。

---

## 核心特性 / Features

- **本地 1M 神经打字节奏（`RhythmGPT-1M`）**：通过 Offscreen Document + Web Worker 在端侧运行 980K 参数 Bivariate MDN Transformer 模型，模拟真实的词内连击叠键（Rollover）、标点停顿、认知思考停顿与退格自纠节奏，并支持 40–120 WPM 目标速度与「自由写作 / 抄写对照」双模式调节；超时或异常时自动无感降级回启发式规则引擎。
- **Paper & Ink 纸墨编辑风侧栏与断点续打**：自适应浅色纸白 / 深色炭墨系统主题，支持 `[[draft: 草稿 => 终稿]]` 行内改写标记、实时字数与耗时估算、光标上下文定位条（Anchor Strip）与持久化 Docs 偏好核对条；草稿、多题队列与断点元数据保存在本地 `chrome.storage.local`（支持一键清空），重启浏览器或换天打开文档检查后可一键「跳过已打前 N 字，从断点继续」。
- **文档已有题干兼容与多题队列**：
  - 光标放在普通正文行时，自动兼容文档上方的标题（`H1`–`H6`）、编号/项目符号列表（`OL` / `UL`）和参考超链接（`A`），仅在光标直接落入列表、链接或表格单元格内时提示退出。
  - 支持「读回题干」一键抓取光标上方邻近题干；支持按 `---` 一键拆分为多题队列（`Q1 / Q2 / Q3...`），并在完成一题后复用同一独立文档窗口连续作答，全部结束后一次移回原窗口。
- **逐键回放核对、失焦续打与自愈**：结合顶层文档导航绑定、防误触遮罩与 Chrome 无障碍树 / Braille 段落镜像读回校验，在短暂加载或窗口失焦暂停后，点击继续可自动重新聚焦独立文档窗口、同步无障碍焦点状态并对齐或单次自愈批内偏移。

---

## 普通用户安装指南 / Quick Install (No Node.js or Git Required)

### 方式一：Chrome Web Store 一键安装（推荐 / Recommended）

1. 前往 Chrome Web Store 扩展页：**[TypeCadence - Chrome Web Store](https://chromewebstore.google.com/detail/typecadence/ojcfhiapjnpgaimohpgeaeabmpopkode)**
2. 点击 **「添加至 Chrome / Add to Chrome」** 完成安装，后续更新将由商店自动推送。
3. 在浏览器工具栏固定并点击 **TypeCadence** 图标即可打开侧栏。

> 商店提审材料、权限说明与 45 秒演示脚本见 [docs/CHROME-WEB-STORE-SUBMISSION.md](docs/CHROME-WEB-STORE-SUBMISSION.md)。

### 方式二：GitHub Releases 离线安装（手动加载 / Manual Offline Install）

1. 前往本仓库右侧 **Releases** 页面，下载最新发布的 `typecadence-v0.3.1-chrome-mv3.zip` 并解压到一个固定文件夹。
2. 在 Chrome 地址栏打开 `chrome://extensions`，打开右上角 **「开发者模式」**。
3. 点击左上角 **「加载已解压的扩展程序」**，选择刚刚解压出的文件夹（包含 `manifest.json` 的目录），即可在浏览器工具栏点击 **TypeCadence** 图标打开侧栏。

---

## 实机使用步骤 / Usage in Google Docs

1. 在可编辑的 Google Docs 文档中使用「编辑」模式，在普通正文行点一下放置光标。
2. 在 Google Docs **「工具 → 偏好设置」** 中核对并关闭会改写原文的自动更正选项（如智能引号、自动列表、自动检测链接、拼写替换等），返回侧栏勾选 **「我已核对 Docs 偏好设置」**（仅需确认一次，扩展会自动记住）。
3. 在侧栏输入或粘贴英文纯文本（或切到 **「多题队列」** 模式用单独一行 `---` 批量拆分多个回答），可先点 **「读回题干」** 确认上方题目与插入点位置。
4. 点击 **「检查光标位置」**；出现 **「可以开始」** 后点击 **「开始写入」**。
   - 若提示无法读回正文或光标，请在 Docs 打开 **「工具 → 无障碍设置」** 并启用 **「启用屏幕阅读器支持」**（含盲文支持）后再试。
5. 运行中支持随时暂停、停止（关闭或重启 Chrome 后草稿、队列与断点均会保留，重新点「检查光标位置」后可一键从断点续打）；完成后若队列还有下一题可直接点 **「继续下一题」**，全部完成后点 **「移回原窗口」**。

---

## 开发者构建与验证 / Developer Build & Verification

需要 **Node.js >= 22.18**（若运行 Python ML 测试则另需 `.venv`）。

```sh
npm ci
npm run typecheck
npm test
npm run package
```

`npm run package` 会先运行类型检查与 `esbuild` 打包至 `dist/`，校验产物完整性与零远程外链后，生成可直接用于加载和商店提审的 `release/typecadence-v0.3.1-chrome-mv3.zip`。

### 浏览器端到端测试与 ML 测试

```sh
# 无头运行完整 Chromium 扩展 E2E 测试（含 37 项核心核对用例 + Phase A 题干/队列用例）
DOCS_HEADLESS=1 node tests/browser.mjs

# 运行 Python 特征对齐与 ONNX 导出/训练单元测试（需配置 ml Python 环境）
.venv/bin/pytest -v ml/tests/
```

---

## 项目结构与技术文档 / Architecture & Docs

- `src/`：扩展 MV3 核心源码（`background.ts`、`debugger.ts`、`runner.ts`、`trajectory.ts`、`rhythm.ts`、`rhythm-onnx-core.ts`、`rhythm-worker.ts`、`queue.ts`、`sidepanel.{html,css,ts}`）
- `models/`：端侧推理资产（`rhythm-1m.onnx`、`model_spec.json`；独立权重与推理包托管于 Hugging Face：[kyf-eng/RhythmGPT-1M](https://huggingface.co/kyf-eng/RhythmGPT-1M)）
- `scripts/`：构建与一键发行打包脚本（`build.mjs`、`package.mjs`）
- `ml/`：RhythmGPT-1M 数据 ETL、特征对齐与 PyTorch/ONNX 训练脚本（不含原始语料）
- [RHYTHM-MODEL-SPEC.md](RHYTHM-MODEL-SPEC.md)：RhythmGPT-1M 架构与 TS/Python 特征对齐规格
- [ROADMAP.md](ROADMAP.md)：工程演进路线与训练数据说明
- [PRIVACY.md](PRIVACY.md)：隐私政策（中英双语）

---

## 许可协议 / License

- 源代码与构建脚本采用 **MIT License**，详见 [LICENSE](LICENSE)。
- 预训练模型权重 `models/rhythm-1m.onnx` 基于 Aalto 136M Keystrokes Dataset 与 KLiCKe Corpus 训练，遵循上游非商业研究与署名条款，详见 [MODEL_LICENSE.md](MODEL_LICENSE.md)。本仓库与任何发行压缩包均**不包含**原始人类击键数据集。
