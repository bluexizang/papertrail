# PaperTrail：证据驱动的科研文献研究助手

让研究者围绕资料持续交流：澄清目标、阅读原文、比较条件、积累笔记、提出可验证假设。

当前版本 **0.7.4**。采用 **LangGraph + LangChain**：LangGraph 组织节点、路由和检查点，LangChain 统一模型、消息与工具；模型按需选择研究动作。

## 开始使用

桌面端和终端共用同一会话记录与 Agent Runtime。桌面端适合阅读、资料管理和查看执行过程；终端适合快速调试，双击 `启动PaperTrail终端.cmd`，或执行：

```powershell
& 'D:\Scoop\apps\anaconda3\current\App\envs\yolov8\python.exe' 'D:\projectsgit\实习项目2\run.py' chat
```

默认恢复最近会话并回放历史；`chat --new` 新建。直接输入下一条消息即可继续，`/history` 阅读历史，`/sessions` 切换会话，`/kb` 管理知识库，`/budget` 查看额度。终端默认完整显示服务返回的推理，`/thinking brief` 或 `/thinking hide` 可调整；回答按 Markdown 排版，工具调用单独显示。桌面端近期对话可打开相同 `thread_id`，历史、模型思考偏好和 Token 用量与终端同步；桌面交互以连续对话为中心，默认折叠过程详情，支持展开原始模型返回与工具记录，并可随时打开资料范围。

先在 `.env` 配置聊天服务；Embedding 和 Tavily 独立配置。已有 `.env` 不覆盖。新安装见 [使用说明](docs/使用说明.md)，详细命令和工程解释见 [终端会话与上下文管理](docs/终端会话与上下文管理.md)。依赖位于项目 `.runtime/site-packages`。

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

当前没有 OCR、跨机器集群或语义蕴含证明。用户资料与必要查询可能发给配置的云服务；trace 含实际研究内容，分享前需审阅。

## 验证与学习

0.7.4 本轮指定解释器全量离线回归 **133/133**、前端回归 **6/6** 通过。前端回归检查过程摘要、详情折叠/展开状态和失败反馈；没有进行桌面 WebView 视觉验收。详见[评测记录](docs/评测.md)。上下文采用稳定前缀与动态状态尾部布局，trace 汇总服务端提示缓存命中/未命中 Token；缺少缓存用量时明确记为未知。模型回答质量基线仍是修改前 0.7.0 的 50 题 QASPER 实测，本轮没有重跑。32K 配置不代表已完成真实 32K 长生成验收。

```powershell
& 'D:\Scoop\apps\anaconda3\current\App\envs\yolov8\python.exe' 'D:\projectsgit\实习项目2\run.py' test
```

[实习学习报告](docs/实习学习报告/README.md) · [架构](docs/架构.md) · [框架开发](docs/LangGraph开发指南.md) · [DeepSeek 接入](docs/DeepSeek接入与思考模式.md) · [评测记录](docs/评测.md) · [评测方案](docs/评测方案.md) · [第三方许可](THIRD_PARTY_NOTICES.md)

修改前的 0.7.0 QASPER 真实基线完成 50/50：原始 Answer F1 26.49、Evidence F1 51.99，无答案标签严格匹配 5/10。这不是新修订流程的重测结果，也不能当作通用正确率。逐题复核发现长答、证据冗余、语义支持不足及一题标签争议，详见评测记录。
