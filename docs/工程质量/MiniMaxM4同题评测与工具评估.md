# MiniMax M4：ICL过拟合同题评测与工具评估

> 历史记录：当前项目运行和评测仅允许 Flash；MiniMax 和 Pro 已停用，历史结果不改变。

2026-12-05，第3/15项。问题仍为“Describe what is known about overfitting in in-context learning.”，题目ID `scholarqa-cs-9b45e458e8c7eabe44f2`。

该历史实验的研究模型为 `MiniMax-M4`，网页使用项目当时的Tavily与文献工具，裁判为 `deepseek-v4-pro`，评分为ScholarQA v5。MiniMax自带搜索与生成类MCP没有混入本次对照。历史执行状态以本机执行进度（本地留存）为准。

## 接入方式与条件

官方同时支持Anthropic和OpenAI兼容接口。本项目已有LangChain OpenAI集成，因此通过 `https://api.minimax.cn/v1` 接入，没有另安装SDK或改换LangGraph。Key仅保存在本机 `.env` 的 `MINIMAX_API_KEY`；默认DeepSeek配置保留。

新增[MiniMax适配器](../../papertrail/minimax.py)沿用LangChain消息、工具参数解析和流式用量处理，额外保留MiniMax的 `reasoning_content`，每轮请求完整回传。模型调用、工具、验证、会话和轨迹仍走项目原链路。[官方OpenAI兼容文档](https://platform.minimax.cn/docs/api-reference/text-openai-api.md)、[工具调用与交错思考](https://platform.minimax.cn/docs/guides/text-m3-function-call.md)。

| 条件 | 本次设置 |
| --- | --- |
| 研究模型 | MiniMax-M4，effort=max，思考开启 |
| 资料库 | 新建空库、新会话；不继承DeepSeek的答案或证据 |
| 可用工具 | 原文献、下载、导入、阅读、网页搜索和网页读取工具 |
| 单次输出上限 | 32768 Token；M4的该上限包含思考消耗 |
| 工作上下文 | 262144 Token |
| 模型/检索/工具上限 | 60 / 60 / 200 |
| 每轮/会话预算 | 200万 / 1000万 Token |
| 评测累计账本 | 400万 Token，包含研究与裁判 |
| 单题/模型请求超时 | 900秒 / 120秒 |
| Embedding | 关闭 |
| 裁判 | deepseek-v4-pro，原v5协议，原专家标准 |

不同厂商的采样和思考强度并不完全等价；本次对齐任务、工具、harness、工作窗口、预算和评分。MiniMax金额没有套用DeepSeek单价：账本记录供应方实际Token，实际金额未知；没有把未知金额写为免费或0。

对照中的DeepSeek网页答案曾经历一次暂停和同会话恢复；本次MiniMax从空库开始，线上资料也可能变化。单题结果只能说明本题表现，不能形成模型总体排名。

## MiniMax工具中哪些值得接

需要分清三种能力，它们的执行位置和权限不同：

| 能力 | 对PaperTrail的价值 | 接入前要做什么 |
| --- | --- | --- |
| 用户附件中的MiniMax MCP：图像、语音、视频生成等 | 可以用于以后朗读文献或制作展示；目前不解决文献检索、引用支撑和上下文问题 | 按具体产品需求选择，不应一次把全部生成工具挂入研究上下文 |
| M Plan MCP：web_search | 可作为现有检索的备用来源 | 确认订阅权限；适配返回结果，保留URL、原文、证据ID与轨迹，并继续过滤已知基准答案路径 |
| M Plan MCP：understand_image | 适合论文图、表、公式截图，补充纯文本解析遗漏的信息 | 先让Agent获取PDF页图或区域图；记录页码、区域和图像来源，不能把图像分析伪装成逐字引文 |
| M4原生多模态输入 | 也可用于论文图表理解，可能不需要再增加一个图片理解MCP | 当前文字阅读工具需要增加图像内容传递和证据表示，模型支持图片不等于项目已能读取论文图表 |
| MiniMax服务端web_search | 可以让模型在一次请求内完成搜索与回答，减少客户端调度 | 当前为Beta，只支持Anthropic Messages和OpenAI Responses路径；需额外处理服务端调用/结果归档及来源过滤，不能直接塞进本次Chat Completions函数工具列表 |

附件中的MCP工具清单来自[MiniMax MCP官方文档](https://platform.minimax.cn/docs/guides/mcp-guide.md)。其中的安装命令和CLI推荐是参考材料，没有在用户电脑上自动执行。

[M Plan MCP官方文档](https://platform.minimax.cn/docs/guides/token-plan-mcp-guide.md)明确列出 `web_search` 与 `understand_image`，并要求订阅Key具有M Plan席位或已购积分权限。当前Key已经能够调用M4，但这不能证明它也有M Plan专属工具权限。本次模型评测无需补充信息；如果后续决定接这些工具，再确认对应权益。

[服务端工具文档](https://platform.minimax.cn/docs/guides/server-tools.md)说明搜索在MiniMax服务端执行，并可返回查询和结果块。接入时需要把这些结果纳入PaperTrail自己的证据归档，不能只保存最终回答。当前文档没有给出域名过滤参数，尚不能确认能否在模型读取搜索结果之前排除评测答案页面；可控评测更适合保留由本地harness执行和过滤的搜索工具。

## 对当前项目的建议

优先级最高的是备用搜索与论文图表读取。前者改善单一来源故障时的可用性，后者弥补文本RAG看不到图表的问题。图像生成、声音克隆和视频生成暂不进入研究主工具集。

这些外部工具不能替代项目自己的来源故障反馈、参数Schema、引用语义评估或上下文工程。新增提供方时仍应复用LangGraph和MCP路由，将外部返回统一为可回读、可引用、可追踪的证据。

本次按用户要求未运行全量回归或重复校验套件，以这道真实研究保存结果。此前165项测试记录属于旧阶段，不代表新增MiniMax适配器已经完整回归。
