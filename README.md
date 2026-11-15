# PaperTrail · 桌面科研知识助手

**论文与文件夹知识库 → 混合检索 → Agent 查证 → 带原文出处的回答。**

PaperTrail 是一个用于学习和实战 **RAG、MCP、LangGraph、LangChain** 的 Windows 本地应用。支持桌面窗口和浏览器工作台；语言模型与 Embedding 通过云端 API 调用，本地负责资料、索引、工具、研究流程和持久化。

[MIT 许可证](LICENSE) · [使用说明](docs/使用说明.md) · [工程学习地图](docs/工程学习地图.md) · [完整验收记录](docs/完整交付与验收.md)

![Windows 桌面文件夹知识库](docs/images/desktop-library.jpg)

## 功能

| 模块 | 实际实现 |
| --- | --- |
| 文件夹知识库 | 递归导入 PDF、Markdown、TXT；手动增量同步；逐文件状态；独立检索范围 |
| 混合 RAG | PDF 物理页与文本行号定位；FTS5、Qdrant 余弦检索、RRF 排名融合 |
| 研究 Agent | 有界 LangGraph 循环，支持问答、跨论文比较、主题综述和补充查证 |
| 两个 MCP 服务 | 本地全文工具与 arXiv/Crossref 在线工具，使用独立 stdio 子进程真实通信 |
| 原文引用 | 来源与范围检查、逐字摘录匹配、失败结论过滤、原始 PDF 页预览 |
| 任务管理 | SSE 节点进度、SQLite 任务历史和检查点、暂停恢复、Markdown 报告下载 |
| 云端推理 | DeepSeek 聊天 API；独立配置的 OpenAI 兼容 Embedding API |
| 检索评测 | 30 题内部检查集，比较关键词、向量、混合检索，保存逐题结果 |

![知识库问答与原文行号引用](docs/images/knowledge-answer.jpg)

截图来自本机真实运行；示例库中的项目笔记是工程说明，不是科研论文或模型效果证据。

## 运行条件

当前发布版本在 **Windows / Python 3.10.19** 上验证。按项目环境要求，入口和 MCP 子进程严格使用以下解释器：

`D:\Scoop\apps\anaconda3\current\App\envs\yolov8\python.exe`

该路径检查不是通用安装器。其他电脑需要准备一致的解释器位置；使用不同环境时，需要自行统一调整 `run.py`、`papertrail/config.py`、启动文件和独立脚本中的路径。仓库目录自身使用相对定位；以下命令以 `D:\projectsgit\实习项目2` 为例。

桌面版还需要 Microsoft Edge WebView2。PDF 原始页预览需要 PATH 中的 Poppler `pdftoppm`；缺少时仍可直接打开原始 PDF。仓库不包含这些系统组件、Python 环境或模型权重。

## 安装与启动

在仓库根目录执行以下 PowerShell 命令，依赖安装在项目目录，避免覆盖原环境的包：

```powershell
& 'D:\Scoop\apps\anaconda3\current\App\envs\yolov8\python.exe' -m pip install --ignore-installed --target 'D:\projectsgit\实习项目2\.runtime\site-packages' --requirement 'D:\projectsgit\实习项目2\requirements.lock.txt' --index-url https://pypi.org/simple
Copy-Item -LiteralPath '.env.example' -Destination '.env'
```

编辑自己的 `.env`，分别填写 `DEEPSEEK_API_KEY`、`EMBEDDING_API_KEY` 与服务地址。聊天与向量接口互相独立；默认配置为 `deepseek-flash` 和百炼 `text-embedding-v4`、1024 维。模型可用性、价格和 API Key 以各自服务商控制台为准。源码不提供共享密钥。

桌面启动：

```powershell
& 'D:\Scoop\apps\anaconda3\current\App\envs\yolov8\python.exe' 'D:\projectsgit\实习项目2\run.py' desktop
```

也可以双击 `启动PaperTrail桌面版.vbs`；`启动PaperTrail桌面版.cmd` 提供可见日志。进入 **我的论文库 → 导入文件夹 → 选择本地文件夹**，完成后点击“使用此知识库”。示例目录为 `examples/知识库示例`。

浏览器启动：

```powershell
& 'D:\Scoop\apps\anaconda3\current\App\envs\yolov8\python.exe' 'D:\projectsgit\实习项目2\run.py' serve --open-browser
```

默认访问 `http://127.0.0.1:8765/`。新克隆的仓库不含预建知识库、历史或 API 配置，需要自行导入资料。设置与诊断页面仅显示配置状态，不向浏览器返回密钥。

## 架构

```mermaid
flowchart LR
    UI[桌面 WebView2 / 本地浏览器] --> JOB[Starlette 与持久化任务队列]
    JOB --> GRAPH[LangGraph 与 SQLite 检查点]
    GRAPH <--> CHAT[LangChain / DeepSeek 云端 API]
    GRAPH <--> MCP1[本地全文 MCP 子进程]
    GRAPH <--> MCP2[在线文献 MCP 子进程]
    MCP1 --> SEARCH[FTS5 + Qdrant + RRF]
    SEARCH <--> EMB[云端 Embedding API]
    MCP2 --> SOURCES[arXiv / Crossref]
    GRAPH --> VERIFY[引用来源与摘录验证]
    VERIFY --> REPORT[结论 / 原文 / 页码或行号 / 报告]
```

研究图依次执行任务梳理、初始检索、研究与工具循环、结构化报告和引用验证。PDF 按物理页解析，文本按原始行号范围定位。向量归一化后按余弦相似度检索，两种检索器的排名通过 RRF 融合：

$$\mathrm{RRF}(d)=\sum_r\frac{1}{60+\mathrm{rank}_r(d)}.$$

在线记录明确区分摘要和文献元数据；导入 PDF 后才可引用全文页码。工具调用、循环和格式修复均有预算约束。

## 验证与评测

2026-11-14 本地验证：**50 项离线测试通过**，另行完成 DeepSeek、百炼、公开文献导入和 Windows 桌面交互的真实调用验收。离线测试中的模型与向量为明确替身，MCP、PDF、存储、索引和网页 API 执行实际代码。

```powershell
& 'D:\Scoop\apps\anaconda3\current\App\envs\yolov8\python.exe' 'D:\projectsgit\实习项目2\run.py' test
& 'D:\Scoop\apps\anaconda3\current\App\envs\yolov8\python.exe' 'D:\projectsgit\实习项目2\scripts\check_environment.py'
```

内部检索检查集包含五篇固定目标论文、25 个有来源问题和 5 个无答案问题；执行时另有一篇高光谱论文作为候选。实际结果：

| 模式 | 文档 Recall@5 | 参考页命中@5 | MRR@5 | 无答案问题返回片段比例 |
| --- | --- | --- | --- | --- |
| 关键词 | 88% | 64% | 0.767 | 60% |
| 向量 | 100% | 96% | 0.953 | 100% |
| 混合 | 100% | 84% | 0.887 | 100% |

这是内部小型检索检查，不评估生成准确率，也不代表外部泛化。混合模式在这套题上没有超过纯向量的参考页命中和 MRR。负例仍返回候选片段，说明检索非空不能证明问题存在答案。来源与版本见 [演示语料](docs/演示语料.md)，题集见 `evaluation/benchmark.json`。

## 数据和边界

- `.env`、`data/`、`outputs/` 和 `.runtime/` 均不纳入版本控制；真实密钥、论文原件、数据库和个人研究记录保留在本地。
- 语义索引会将文本与查询发给配置的 Embedding 服务；必要证据与问题会发给聊天服务。导入时可关闭语义索引，仅建立关键词索引。
- 引用匹配证明摘录存在，无法独立证明结论在语义上成立。复杂公式、表格和实验细节需核查原始文件。
- 暂不提供扫描件 OCR、后台文件监视、自带 Python 的独立 EXE 或公网多用户服务。应用默认只监听本机地址。
- 公开文献服务可能限流；应用缓存在线元数据并保留失败任务供重试。恢复中断节点可能重复执行尚未提交的云端请求。

## 来源与贡献

研究流程参考 [LangChain Open Deep Research 固定提交](https://github.com/langchain-ai/open_deep_research/tree/1b7d2e80db9faa586165c60e09096dbbfd483a64)。`references/odr-1b7d2e8/` 是保留原始 MIT 许可的部分源码快照，用于阅读与审计。

本项目独立实现论文与文本入库、混合 RAG、MCP 服务与路由、引用校验、检查点与后台队列、桌面/网页界面、文件夹同步和检索评测。自身代码使用 [MIT](LICENSE)，第三方权利声明见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
