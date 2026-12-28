# PaperTrail：证据驱动的科研文献研究助手

[公开版本与离线核验](docs/公开版本说明.md) · [研发进度看板](docs/项目研发/看板.md) · [路线图](docs/项目研发/路线图.md) · [开发交接](docs/项目研发/进度.md)

**求职项目说明**　[PaperTrail 项目与双岗简历素材](docs/求职学习/PaperTrail项目.md)包含可选简历段落、项目架构和实测数字。打开[三道数据追问](docs/求职学习/PaperTrail数据追问.html)可离线切换样本单位、候选数量和检索范围。在项目根目录，第一条命令复算历史数字，第二条用合成资料与脚本模型现场演示错引修订、手记授权和预算竞争。两条都无需模型密钥。

```powershell
& 'D:\Scoop\apps\anaconda3\current\App\envs\yolov8\python.exe' -B scripts/check_interview_metrics.py
& 'D:\Scoop\apps\anaconda3\current\App\envs\yolov8\python.exe' -B run.py test --suite interview
```

**求职学习**　[项目总图](https://papertrail-study-atlas.xiznagblue.chatgpt.site/#panorama) · [一篇论文如何成为研究判断](https://papertrail-study-atlas.xiznagblue.chatgpt.site/#flow) · [Agent 开发](https://papertrail-study-atlas.xiznagblue.chatgpt.site/#panorama/6) · [后端设计](https://papertrail-study-atlas.xiznagblue.chatgpt.site/#panorama/16) · [双岗白板](https://papertrail-study-atlas.xiznagblue.chatgpt.site/whiteboard.html) · [本机源码实操](docs/求职学习/一小时源码实操.md) · [36 页图册](docs/求职学习/全景课堂/PaperTrail-Atlas.pdf)

公开学习站只提供静态课件和互动练习。研究工作台仍在本机运行。

终端输入 `/project create 我的课题` 创建本地项目，`/project add 问题 增益是否来自训练时长？` 记录问题。已交付结构化回答可用 `/project candidates` 查看可收录内容。详见[项目记录与证据快照](docs/实习学习报告/10_项目记录与证据快照.md)。

输入 `/project matrix` 将已收录的文献发现按论文和栏目并排查看。用 `/project timeline` 获取修订序号，新会话可用 `/project fork 父项目ID 序号 分支名` 独立探索。在父项目用 `/project merge 分支ID` 预览差异，核对后再确认合并。

[2026-12-27 科研流程验收](docs/工程质量/科研流程验收_20261227.md)串起合成论文入库、检索、引文校验、修订与导出。可在项目根目录运行以下命令，无需模型密钥。

```powershell
& 'D:\Scoop\apps\anaconda3\current\App\envs\yolov8\python.exe' run.py test --suite workflow
```

[2026-12-21 运行验收](docs/工程质量/运行验收_20261221.md)覆盖 213 项离线回归与 26 项故障专题。独立的本地只读请求默认最多 4 路并行，`MAX_PARALLEL_READS=1` 可恢复串行。用 `run.py test --suite runtime` 复测本机检索、数据库启动及历史工具观察。

让研究者围绕资料持续交流：澄清目标、阅读原文、比较条件、积累笔记、提出可验证假设。

当前版本 **0.8.0**。采用 **LangGraph + LangChain**：LangGraph 组织节点、路由和检查点，LangChain 统一模型、消息与工具；模型按需选择研究动作。

## 开始使用

桌面端和终端共用同一会话记录与 Agent Runtime。桌面端适合阅读、资料管理和查看执行过程；终端适合快速调试，双击 `启动PaperTrail终端.cmd`，或执行：

```powershell
& 'D:\Scoop\apps\anaconda3\current\App\envs\yolov8\python.exe' '.\run.py' chat
```

默认恢复最近会话并回放历史，`chat --new` 新建。用 `/sessions` 列出最近 30 条，`/sessions 2` 翻到第二页。`/use 1` 打开最后展示的一页中的第 1 条，也可以用 `/use 完整ID` 或唯一前缀跨页查找。纯数字编号用 `/use id:1`。切换尝试会取消原手记候选和待发预览。详见[会话切换与范围复核](docs/工程质量/会话范围与重试复核_20261228.md)。

`/history` 阅读历史，`/kb` 管理知识库，`/budget` 查看额度。终端默认完整显示服务返回的推理，`/thinking brief` 或 `/thinking hide` 可调整。回答按 Markdown 排版，工具调用单独显示。桌面端近期对话可打开相同 `thread_id`，与终端共享历史、思考偏好和 Token 用量。桌面默认折叠过程详情，可查看原始模型返回、工具记录和资料范围。

先在 `.env` 配置聊天服务；Embedding 和 Tavily 独立配置。已有 `.env` 不覆盖。新安装见 [使用说明](docs/使用说明.md)，详细命令和工程解释见 [终端会话与上下文管理](docs/终端会话与上下文管理.md)。依赖位于项目 `.runtime/site-packages`。

当前模型策略：桌面、终端、Agent、评测生成和模型裁判统一使用 `deepseek-flash`；官方 DeepSeek API 当前将此名称路由至 DeepSeek-V4.1-Flash-1017。历史 Pro 裁判结果保留为历史记录，新 Flash 评分使用独立目录，不与旧评分混写。非 Flash 的 `DEEPSEEK_MODEL` 或 `--judge-model` 会被拒绝；MiniMax 模型工厂当前停用。Embedding 为独立服务，仍可能产生单独费用。

本地桌面入口可双击 `启动PaperTrail桌面版.vbs`；由 Python 与 WebView2 启动，尚未打包独立 exe。新建研究与已有会话使用同一对话布局；输入框留在对话底部，知识库/RAG 范围按需展开，额度与模型设置收在会话设置中。知识库与 RAG 库支持建立、切换和删除。

## 默认额度

单次生成 **32K（32768）**；每条用户消息触发的累计模型输入输出 **200 万**；会话累计 **1000 万**。不足时暂停，追加后自动继续原轮次：

```text
/budget add tokens 1000000
/budget add session 5000000
```

每轮另有 60 次模型、60 次搜索、200 次工具处理后备限制，均可追加。工作输入窗口默认约 262144 Token，模型窗口配置为 100 万并预留输出；估算含消息、工具 Schema 和推理。旧轮次形成有界摘录，原始档案独立保存。本地估算和未知用量预留不是精确账单，以服务 usage 和账户计费为准。

## 模块与能力

| 模块 | 职责 |
| --- | --- |
| terminal.py / cli.py | 交互命令、历史回放、Markdown、推理和工具事件 |
| runtime.py / graph.py | 会话作用域、LangGraph 节点、路由、原生检查点与恢复 |
| sessions.py / budgets.py | SQLite 状态、档案、租约、累计用量和追加额度 |
| context.py / tokens.py / model.py | 输入规划、本地估算、模型协议与流式响应 |
| tools.py / responses.py | 动作范围、证据和回答契约 |
| library.py / folders.py | 解析、FTS5、向量检索、RRF、原文阅读与引用库 |
| mcp_client.py / *_server.py | 本地工具、arXiv/Crossref、Tavily 网页工具 |
| tracing.py | 完整运行记录与评测数据 |

可直接交流、主动澄清、查找与阅读资料，不要求每轮先检索。文献事实核对来源和逐字引用，分析与研究假设分别标注。桌面单次最多导入 50 份文件，可关联单个文件夹并建立独立 RAG 范围。知识库组织文献，RAG 库进一步限定检索范围；两者共享底层论文索引。数据仍保存在本机，没有跨机器集群。

`respond` 提交完整草稿，独立 `verify` 节点通过后才交付。校验失败会返回具体结论、引用、位置与原因，通过条件边回到研究模型；模型可补查工具或修改措辞后重新提交。原稿与其余结论保留；预算不足时保留草稿及校验反馈暂停，追加后继续原轮次。

扫描图片页在本地用 RapidOCR 识别后进入关键词及可用的向量索引；图目录、PDF 页面与局部图像通过文献 MCP 工具供模型按需查看和引用。检测规则是页面含图片且提取文字少于 40 个非空白字符；识别页和未识别页由导入结果报告。原页图像缓存在数据目录，模型收到的是图片内容；当前图注目录由文字匹配生成，不做自动图框定位。

新导入的 PDF 使用 pypdf layout 模式；已有索引保留原解析结果。模型可列出论文目录并选择一篇或多篇，通过 `read_full_papers` 阅读全部已入库文字，也可组合现有检索与分段阅读工具。模型可以通过 `manage_context` 主动检查、压缩、移出和回读工作上下文，原始消息与修改历史保存在会话数据库。

目前没有跨机器集群或语义蕴含证明。用户资料与必要查询可能发给配置的云服务；trace 含实际研究内容，分享前需审阅。

## 验证与学习

0.8.0新增[工程质量审查与评测报告](docs/工程质量/README.md)：120题原文锚点基准、范围过滤/切分/引用/上下文等隔离实验、4题四组真实模型先导和140项离线回归。完整24项矩阵的已完成、未完成及证据边界均在报告中；不把检索召回当作答案正确率。

后续另接入[ScholarQA-CS多论文补充评测](docs/工程质量/ScholarQA补充评测.md)：100个问题、110份专家标注，执行输入与金标分离。网页开关阶段完整离线回归 **165/165通过**；用户指定的[20题批次](docs/工程质量/ScholarQA20题结果与人工复核.md)已结束，17题生成完整答案、16题评分完成。16题原裁判的要点覆盖均值64.00%、结构化结论支持均值86.34%；3题生成失败、1题裁判失败保留原始记录。另完成6个诊断条目与第17题的Codex二次复核，单独报告，不作为人工金标。未完成100题全量模型评测。[ICL网页单题重测](docs/工程质量/ICL过拟合网页单题评测.md)已修复阻断点并沿用原会话恢复完成：覆盖40%、结构化结论支持84.62%；本次未重跑校验套件。

历史0.7.4指定解释器全量离线回归 **133/133**、前端回归 **6/6** 通过。前端回归检查过程摘要、详情折叠/展开状态和失败反馈；没有进行桌面 WebView 视觉验收。详见[评测记录](docs/评测.md)。上下文采用稳定前缀与动态状态尾部布局，trace 汇总服务端提示缓存命中/未命中 Token；缺少缓存用量时明确记为未知。模型回答质量基线仍是修改前 0.7.0 的 50 题 QASPER 实测，本轮没有重跑。32K 配置不代表已完成真实 32K 长生成验收。

```powershell
& 'D:\Scoop\apps\anaconda3\current\App\envs\yolov8\python.exe' '.\run.py' test
```

[实习学习报告](docs/实习学习报告/README.md) · [架构](docs/架构.md) · [框架开发](docs/LangGraph开发指南.md) · [DeepSeek 接入](docs/DeepSeek接入与思考模式.md) · [评测记录](docs/评测.md) · [评测方案](docs/评测方案.md) · [第三方许可](THIRD_PARTY_NOTICES.md)

修改前的 0.7.0 QASPER 真实基线完成 50/50：原始 Answer F1 26.49、Evidence F1 51.99，无答案标签严格匹配 5/10。这不是新修订流程的重测结果，也不能当作通用正确率。逐题复核发现长答、证据冗余、语义支持不足及一题标签争议，详见评测记录。
