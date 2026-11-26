# 05｜Agent、MCP 与持久会话

[学习入口](README.md) · [下一章](06_桌面分库与工程设计审计.md)

## 模型与执行环境的契约

模型收到工具 Schema，返回 AIMessage.tool_calls。它只是提议；Harness 验证工具是否可用、参数是否合法、资料范围和预算是否允许，再执行。每个请求用原 call ID 对应一个 ToolMessage。

当前会话动作包括 ask_user、respond、update_research_notes、read_research_notes、recall_conversation、read_evidence。它们不调用文献 MCP，直接操作本会话状态或结束本轮。文献工具包括 `download_arxiv_paper` 与 `import_downloaded_paper`：前者只下载，后者只从固定暂存目录导入当前知识库。工具边界不允许模型提供任意文件路径。

外部动作执行已发现的 StructuredTool.ainvoke，由其回调进入 ToolClient。MCP 客户端用指定 Python 启动 stdio 服务、初始化、发现 Schema、调用工具并检查 isError 与结构化返回。MCP 提供协议，研究策略由模型结合当前状态选择。

## 三种资料模式

| 模式 | 可用来源 |
| --- | --- |
| local | 本地目录、全文和会话工具 |
| combined | 本地 + 学术在线 + 网页工具 |
| online | 学术在线、网页工具、公开 PDF 下载、显式本地导入 + 会话工具，本地全文阅读/检索工具不可见 |

指定引用库后，搜索只能在该库论文中进行，浏览工具也检查论文 ID 或片段所属论文。切换库、论文范围或资料模式，开始新的作用域工作上下文；旧范围的档案仍在数据库，当前 recall 只能查本范围。

## LangGraph 的实际执行

图节点是 dispatch、model、tools、verify、pause。model 调用 LangChain 模型；tools 每步处理一个请求；respond 暂存完整草稿，dispatch 优先将它送入 verify。通过后交付，失败经 research 条件边回到 model，由模型决定补查或重写。respond 的唯一 ToolMessage 在 verify 后写入。pause 保留预算暂停状态；普通讨论或 ask_user 仍可交回用户，正在修订的草稿须重新 respond。

## 两类持久存储

LangGraph 的 AsyncSqliteSaver 将检查点写入 graph_checkpoints.sqlite3，durability=sync 等待当前检查点落盘再推进。其 thread_id 是用户会话 ID 与 turn_id 的组合；一次用户消息可以多次恢复，新消息开启新轮次并带入业务工作记忆。

sessions.sqlite3 管理租约、最新业务观察、完整问答档案与证据。恢复时从该表取回已提交观察，用 aupdate_state(..., as_node='dispatch') 对齐图检查点，再 ainvoke(None) 继续。这样覆盖业务已提交、图检查点尚未完成的故障窗口。两类存储和外部服务没有共同事务，仍不承诺跨服务精确一次。

## 状态提交

开始处理用户消息时取得租约。模型调用前提交计数；收到工具提议后提交消息；每个工具结束后提交观察、笔记和证据。租约随提交续期，过期被其他执行者取得后，旧执行者的更新被拒绝。

当前租约为五分钟，单模型调用默认限时 120 秒并留 5 秒处理余量。硬杀进程可能需要等租约过期后恢复。不能假定运行记录里的最后一个事件已经和云端服务构成全局事务。

## 恢复算法

找到最近一个 AIMessage，只检查它后面的 ToolMessage。尚未得到回应的工具请求是待执行集合。这样一个批次前半成功、后半失败时，恢复只补做未提交的请求。

若用户直接发送新的方向，先为旧的未完成提议写入“被新消息取代”的观察，再加入新 HumanMessage，避免把旧动作误当作新任务执行。

模型请求失败后没有新 AIMessage，恢复会再次请求模型。外部请求已成功但本地未提交时，可能重复执行；当前读取工具主要依赖内容身份与缓存降低重复成本，并不承诺跨服务精确一次。

## 上下文与档案

上下文按稳定性分块：系统规则与固定工作区（资料范围、ID/标题目录）置于消息前部；用户对话保持原序；易变化的预算、研究笔记、当轮回答偏好、证据目录和历史索引放在请求末尾。工作区 JSON 使用稳定键序和紧凑编码，减少内容相同却因序列化差异造成的缓存前缀变化。回答偏好是根据本轮任务推导的，因此不属于固定前缀。

历史摘要只解析终态为 ready、且 respond 工具调用收到同一 call ID 的 `delivered` 回执的轮次。事实文本与 chunk_id 被压成有界索引；未通过校验的草稿、暂停或失败轮次不当作结论。索引不是证据，模型需用 `read_evidence` 取回原文，或用 `recall_conversation` 找回完整问答。

压缩边界分三档：**不压缩**系统规则、当前用户问题、持久笔记、准确预算、引用修订回执、工具调用配对和证据目录 ID；**可压缩**已完成的旧轮与大型工具观察，仍保留原档案和回读 ID；**灰度压缩**已解决问题与已交付回答的解释文字，只进入短摘录，用户确认的长期约束和未完成事项必须写入笔记，关键引用则由 evidence_id 指向原文。历史摘要是有界导航，不得当作证据。工作区指标对比压缩前后的本地估算 Token、字符、稳定前缀和动态尾部。该估值不是服务实耗。

0.7.3 的 `attempt_usage.prompt_cache.requests` 逐模型响应记录服务端缓存 hit/miss Token、比例和 usage 状态；轮次汇总只对已知请求按输入 Token 加权，缺缓存字段的请求计为未知。`tool_schema_sha256` 与 `prompt_layout_version` 用来区分不同请求布局。DeepSeek 缓存由服务端 best effort 管理，稳定前缀只能提高复用机会，不能保证命中。实际调用的 input Token 来自服务 usage；压缩前的 token 数无法从已发送请求中直接得知，因此本地压缩率只作为估算指标，质量仍需用保真标注样本做压缩/不压缩对照。

read_evidence 可取回正文窗口；recall_conversation 查找历史问答。研究笔记帮助保存当前目标，但模型写入的笔记本身不是已经验证的事实。

## 预算

默认每轮 60 次搜索、60 次模型调用和 200 次工具处理，单次输出32768、轮累计200万、会话累计1000万 Token。操作仍检查 Schema 和范围；额度不足暂停，终端 /budget add 追加后自动恢复原 turn_id，待执行工具不丢失。/resume 本身不增加额度。

请求前预留估算输入加最大输出，收到 usage 后结算；失败或缺usage保留估算。旧会话从已有 AI 消息导入已知usage并去重，不能还原以前缺失的消耗。

输入窗口默认262144，以本地近似计数包含消息、工具Schema和推理，预留输出与4096余量。JSON 感知观察压缩、整轮移出、有界历史索引只影响模型视图；完整档案保留。当前轮仍超限会暂停，允许调整context后续接。它不是精确计费或跨服务精确一次保证。压缩是否保住任务效果，还需用标注的追问、用户纠正和必需 evidence_id 做质量对照；工程用例通过不等于回答质量已证实。

练习：复述“用户改方向”和“恢复未完成请求”的区别。为什么只检查最近 AIMessage 后的 ToolMessage？为什么服务端成功后仍可能重发？

源码：[papertrail/graph.py · run_graph](../../papertrail/graph.py#L499)、[papertrail/sessions.py · SessionStore.acquire](../../papertrail/sessions.py#L174)、[papertrail/context.py · build_context](../../papertrail/context.py#L207)。

## DeepSeek 接入与截断边界

create_chat_model 返回继承自 LangChain ChatDeepSeek 的适配类。默认开启思考；reasoning_content 保存在 AIMessage.additional_kwargs 中，随消息和原生图检查点保存。工具请求回传这些历史字段。旧非思考记录使用空字段，不构造不存在的推理。

finish_reason=length 时，模型节点保存 partial_response、计入用量并以 incomplete/paused 交回用户。部分工具 JSON 不执行，也不作为完整 AIMessage 放入下一次工具队列。/resume 重试该模型步骤，仍受原轮次数预算约束。成功后向图状态显式写入 partial_response=None；仅从 Python 字典 pop 不足以清空 LangGraph 已有通道值。

详见 [DeepSeek 接入说明](../DeepSeek接入与思考模式.md) 与 [上下文和预算](../终端会话与上下文管理.md)。本地 Token 估算包含 Schema/推理并预留输出，5百万字符是后备阈值；服务 usage 负责实际结算，未知消耗保留估算。
