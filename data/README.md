# 节奏数据首批交付

2026 年 12 月 4 日核对。6 个会话片段共 298 条统一事件，仅用于核对字段与重放时序。原始样本在 `_raw/`，导入结果在 `samples/`，两处均为本地数据。部分来源对再分发另有限制。

## 来源、许可与实际资产

| 数据集及用途 | 本次核对的资产 | 许可与署名 |
| --- | --- | --- |
| **KLiCKe**，作文与配套抄写 | 作者给出的 Drive 发布目录。`TypingTests.zip` 共 249,855,984 字节，从中按范围提取 `TypingTests/csv/10010800_TYPING3_1.csv`。另检查同包 `10010800_TYPING1.csv`，这是交替按键，导入样本使用 `TYPING3_1` 抄写。`WritingTask.zip` 共 699,610,000 字节，从中提取 `WritingTask/keystrokelogs/csv/10010800.csv`。两个 ZIP 内均无单独许可文件或版本标签。 | Lab 发布页为 KLICKE 数据标注 © 2024 The Learning Agency Lab、CC BY 4.0。作者论文将研究数据指向 GitHub→Drive，GitHub 的 MIT 文件随仓库 README 发布。Drive ZIP 内未找到覆盖这两个文件的独立授权。本批按本地研究用途留存，引用 Tian、Crossley、Van Waes 及 Lab。分发该镜像资产前需取得覆盖两个 ZIP 的明确许可说明。[Lab 发布与许可](https://the-learning-agency-lab.com/learning-exchange/klicke-dataset/) · [作者论文](https://doi.org/10.17239/jowr-2025.17.01.02) · [作者仓库](https://github.com/terryyutian/KLiCKe-Corpus) · [实际 Drive 资产](https://drive.google.com/drive/folders/13Q02Mvj7T-T1OpZzkEqfHwqM7oI61lLR?usp=sharing) |
| **Aalto 136M**，抄写节奏基线 | 官方 `Keystrokes.zip`，1,572,785,433 字节，服务器 `Last-Modified` 为 2018-03-29。按范围下载目录和两个成员 `Keystrokes/files/readme.txt`、`Keystrokes/files/100001_keystrokes.txt`，校验 ZIP CRC。导入其首个完整句子。 | 以压缩包内 `readme.txt` 的条款为准。仅供署名的非商业研究及项目使用。引用 Dhakal、Feit、Kristensson、Oulasvirta，CHI 2018。[发布页](https://userinterfaces.aalto.fi/136Mkeystrokes/) · [官方 ZIP](https://userinterfaces.aalto.fi/136Mkeystrokes/data/Keystrokes.zip) · [论文](https://doi.org/10.1145/3173574.3174220) |
| **KUPA-KEYS**，同一作者的抄写与自由写作外部验证 | Hugging Face 提交 `fa80c93fd9b9270e8b2bff473d7ce7a41478b0f0`，下载同版本的 `README.md`、`DatasetDescription.md`，并从 `KUPA-KEYS-TASK-1.csv` 与 `KUPA-KEYS-TASK-2.csv` 分别下载 `0–262143` 字节。两个请求均返回 HTTP 206。导入只读取完整记录。 | 同版本的数据卡标注 CC BY-NC-SA 4.0。非商业使用，署名 Velentzas 等。如分享改编，沿用相同许可并说明转换。任务二原提示题及整段快照未进入样本。[锁定版本和许可](https://huggingface.co/datasets/ALTACambridge/KUPA-KEYS/tree/fa80c93fd9b9270e8b2bff473d7ce7a41478b0f0) · [论文](https://aclanthology.org/2024.lrec-main.938/) |
| **Conijn**，非文本修订标签验证 | DataverseNL v2.1，文件 `log_info.csv`（18241）和 `session_info.csv`（18242），下载 `format=original` 文件。用 `fileno` 对应会话任务，导入 12 条带标签的事件。 | DataverseNL v2.1 的自定义使用条款为 CC BY-NC 4.0，引用数据集 DOI 与作者。公开资产只有非文本列，未见可用于作者划分的可靠 ID。[资产及条款](https://dataverse.nl/dataset.xhtml?persistentId=doi:10.34894/NY0DSS) · [大学档案](https://research.tilburguniversity.edu/en/datasets/a-process-oriented-dataset-of-revisions-during-writing/) |
| **ScholaWrite**，后续跨会话修订 | 本批仅核对论文、数据卡和访问条款，尚未下载受访问控制的资产。 | 卡片显示 Apache-2.0，并有使用限制和申请条件。条款限制再分发、反向识别与许可范围外使用。按实际可访问版本及附加条款决定以后纳入范围。[访问条款](https://huggingface.co/datasets/minnesotanlp/scholawrite#term-of-use) · [论文](https://aclanthology.org/2026.acl-long.1606/) |

### SHA-256

| 本地文件 | SHA-256 |
| --- | --- |
| `klicke-copy-transcription.csv` | `367940463de369d3121fd0bbc77c3cfd7ee4e2cf5cd5d2c295274e674fb6481d` |
| `klicke-writing.csv` | `68cbbf8f0a3df7e207cae75a169c74418236d454dccf5eb98cc196c04de3461d` |
| `aalto-readme.txt` | `c81fcbee7e98e53a5bc789074207ec338e66edd204bbf9a160c8edfaf098a08c` |
| `aalto-participant.txt` | `abfefdd27a909b5f468e10b8375559161ad53cbf2aab16c703135b0257a94a53` |
| `kupa-README.md` | `1a342fe57569173b1747677851e957403b5abeeff2e31091387d0672b2994a2e` |
| `kupa-DatasetDescription.md` | `11b3889acd8c48e7dc6e83041cb72bcd783dcb017352090ef2e65675bd207be3` |
| `kupa-task1-prefix.csv` | `cc36715295f0095226f3e7f6dacc679f23afc53cd57ff6998423c8d9a7fe5054` |
| `kupa-task2-prefix.csv` | `7a91bd5a0567302216a41ed9153b866dc87e9e6942903f026c8c1bd3f8d3b864` |
| `conijn-log_info.csv` | `c7a13f38af621824d49e22ccfeef022d1b0bdea05f401df8dc2f42d575010579` |
| `conijn-session_info.csv` | `70643651abcc41319d6a995477266c3c5cb25a0b573339fe0aac0cccfac6fb6f` |

## 统一事件与重放

运行 `python3 data/import_samples.py` 重建四份 JSON Lines。每行由 [事件格式](event.schema.json) 定义。`t_ms` 以各样本首事件为零点，`seq` 确定同一时刻的顺序。按 `session` 依次读取 `key_down`、`key_up` 可重放按压和间隔，包括先按下下一键再抬起上一键的重叠行为。

| 样本 | 事件 | 观察字段 |
| --- | ---: | --- |
| `aalto-136m.jsonl` | 98 | 原始按下和抬起，保留键值与键码。源文件没有光标。 |
| `klicke.jsonl` | 113 | 同一作者的抄写与作文，保留按键、指针事件、`Activity`、文本变化和原行光标。编辑事件借用原行的按下时刻及光标，`source_row` 表示这一来源。 |
| `kupa-keys.jsonl` | 75 | 同一参与者的两种任务，保留键值、物理键码、修饰键、选区和缓冲区更新。下载文件将更新事件写为 `input`，发布说明也列有 `insert`。两种标签均能导入。 |
| `conijn-revisions.jsonl` | 12 | 修订类别、开始结束、即时修订标记和增删计数。用来重放修订时间轴。 |

样本只含转换所需的字段。KUPA 的累计文本快照、人口统计字段和绝对时间均未导入。参与者别名仅在来源内分组，Conijn 的参与者为空值。以后评估时，先在各公开语料内按已验证的作者标识划分训练、验证和测试，固定并保存划分后再采样事件。同一作者的两种任务放在同一分组。KUPA-KEYS 留作外部验证，Conijn 用于检查修订提取逻辑。

## 本地自录方案

每位自愿参与者先做两次英文抄写，每次约 2 分钟，再做两次自由写作，每次约 3 分钟。抄写采用短句与段落，自由写作采用一个日常主题。每次从本地独立测试页手动点「开始记录」，在文本框完成后点「停止」。参与者可预览并决定是否保存会话。记录相对毫秒时间、按下和抬起、选区和实际编辑动作，按同一事件格式保存为本地 JSON Lines。匿名会话号、粗粒度设备类型和键盘布局记在旁附会话记录中。采集只覆盖主动开启时的专用文本框。书写题使用非敏感内容，参与者可删除数据。

每次新开会话时记录任务类型与设备布局，同一人的校准使用会话级留出。至少保留一个未用于调参的抄写会话和一个自由写作会话。先和固定节奏比较键间隔、长停顿以及词与段落边界停顿。当前交付截至方案与导入样本。
