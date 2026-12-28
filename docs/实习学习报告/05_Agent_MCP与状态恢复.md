# 05｜Agent、MCP 与持久会话

[学习入口](README.md) · [下一章](06_桌面分库与工程设计审计.md)

## 模型与执行环境的契约

模型收到工具 Schema，返回 AIMessage.tool_calls。它只是提议；Harness 验证工具是否可用、参数是否合法、资料范围和预算是否允许，再执行。每个请求用原 call ID 对应一个 ToolMessage。

当前会话动作包括 ask_user、respond、update_research_notes、read_research_notes、recall_conversation、read_evidence、manage_context。它们不调用文献 MCP，直接操作本会话状态或结束本轮。文献 MCP 的 `read_full_papers` 可按论文 ID 读取一篇或多篇已入库全文；`download_arxiv_paper` 与 `import_downloaded_paper` 分别负责下载和从固定暂存目录导入。

外部动作执行已发现的 StructuredTool.ainvoke，由其回调进入 ToolClient。MCP 客户端用指定 Python 启动 stdio 服务、初始化、发现 Schema、调用工具并检查 isError 与结构化返回。MCP 提供协议，研究策略由模型结合当前状态选择。

论文图文能力也由现有文献 MCP 暴露：`list_figures`、`view_pdf_page`、`read_figure` 使用论文 ID，受当前资料范围限制。服务在本地渲染页面并返回证据元数据；图节点根据本轮回执加载缓存图片，以多模态消息发送 DeepSeek Flash，`read_evidence` 可在会话范围内回读已取得的页面图片。会话保存页面来源和缓存文件名，不在会话及 trace 中重复保存 base64；恢复时需要该缓存文件仍存在。

`search_passages.top_k`、`find_in_paper.limit` 和 `read_paper.limit` 的真实范围都是 1—8；当前 MCP Schema 已显式声明该范围，模型可在工具说明中看到，执行器也会在远程调用前校验。此次修正没有把上限扩大。后续 B/C 对照尚未完成质量评分，因此暂不能断言修正或批量调用提示一定减少总 Token。

## 三种资料模式

| 模式 | 可用来源 |
| --- | --- |
| local | 本地目录、全文和会话工具 |
| combined | 本地 + 学术在线 + 网页工具 |
| online | 学术在线、网页工具、公开 PDF 下载、显式本地导入 + 会话工具，本地全文阅读/检索工具不可见 |

指定引用库后，搜索只能在该库论文中进行，浏览工具也检查论文 ID 或片段所属论文。切换库、论文范围或资料模式，开始新的作用域工作上下文；旧范围的档案仍在数据库，当前 recall 只能查本范围。

## LangGraph 的实际执行

图节点是 dispatch、model、tools、verify、pause。model 调用 LangChain 模型；tools 每步处理一项操作或一批独立本地读取；respond 暂存完整草稿，dispatch 优先将它送入 verify。通过后交付，失败经 research 条件边回到 model，由模型决定补查或重写。respond 的唯一 ToolMessage 在 verify 后写入。pause 保留预算暂停状态；普通讨论或 ask_user 仍可交回用户，正在修订的草稿须重新 respond。

## 两类持久存储

LangGraph 的 AsyncSqliteSaver 将检查点写入 graph_checkpoints.sqlite3，durability=sync 等待当前检查点落盘再推进。其 thread_id 是用户会话 ID 与 turn_id 的组合；一次用户消息可以多次恢复，新消息开启新轮次并带入业务工作记忆。

sessions.sqlite3 管理租约、最新业务观察、完整问答档案与证据。恢复时从该表取回已提交观察，用 aupdate_state(..., as_node='dispatch') 对齐图检查点，再 ainvoke(None) 继续。这样覆盖业务已提交、图检查点尚未完成的故障窗口。两类存储和外部服务没有共同事务，仍不承诺跨服务精确一次。

## 状态提交

开始处理用户消息时取得租约。模型调用前提交计数；收到工具提议后提交消息；单项执行或并行批次结束时提交观察、笔记和证据。持有者在有效期内保存才会续期。已过期但尚未被接管时，可以补交迟到回执，不能借此延长租约或开始新派发。接管后，旧执行者写入会被拒绝。

**为何界面断线后不必重读两篇论文？** 文字片段会直接发给进度回调。模型和工具的五类完成通知则先排队，节点提交业务状态后才按序发送。第一条通知被取消时，第二条读取的回执也可能已保存。先查业务状态与未完成的提议，再决定恢复什么。参见[事件流和故障实测](../工程质量/系统审查与真实数据流.md#4-推理与文字怎样到达用户)。

当前租约为五分钟，单模型调用默认限时 120 秒并留 5 秒处理余量。硬杀进程可能需要等租约过期后恢复。不能假定运行记录里的最后一个事件已经和云端服务构成全局事务。

## 恢复算法

找到最近一个 AIMessage，只检查它后面的 ToolMessage。尚未得到回应的工具请求是待执行集合。这样一个批次前半成功、后半失败时，恢复只补做未提交的请求。

若用户直接发送新的方向，先为旧的未完成提议写入“被新消息取代”的观察，再加入新 HumanMessage，避免把旧动作误当作新任务执行。

模型请求失败后没有新 AIMessage，恢复会再次请求模型。外部请求已成功但本地未提交时，可能重复执行；当前读取工具主要依赖内容身份与缓存降低重复成本，并不承诺跨服务精确一次。

## 上下文与档案

`manage_context` 是一个 LangChain 工具，按 `action` 提供 inspect、select、compact、externalize、discard、rewrite、recall、restore、history 和 rollback。模型通过 inspect 获取条目 ID，再提交操作；compact/rewrite 的文本由当前模型自己提供，没有额外摘要模型调用。select 保留指定内容，recall 分段回读原文。每步提交时原始消息和修改事件写入会话数据库，工作视图的覆盖内容与选择状态随会话恢复。模型不能通过这个工具改写系统、用户消息及工具调用配对；原始证据记录独立保存。较早的未选中轮次仍可能移出工作窗口，原始档案与工作视图分开。

上下文按稳定性分块：系统规则与固定工作区（资料范围、ID/标题目录）置于消息前部；用户对话保持原序；易变化的预算、研究笔记、当轮回答偏好、证据目录和历史索引放在请求末尾。工作区 JSON 使用稳定键序和紧凑编码，减少内容相同却因序列化差异造成的缓存前缀变化。回答偏好是根据本轮任务推导的，因此不属于固定前缀。

历史摘要和已核验的证据索引有不同门槛。可见的历史记录可以保留问题和状态，`ready` 与 `awaiting_user` 还可以附回答摘录。只有 `ready` 且 `respond` 获得同一 call ID 的 `delivered` 回执，才会从这次提交提取事实文本和 chunk_id，构成结构化证据索引。模型可用 `read_evidence` 回查原文，或用 `recall_conversation` 查找完整问答。

压缩边界分三档：**不压缩**系统规则、当前用户问题、持久笔记、准确预算、引用修订回执、工具调用配对和证据目录 ID；**可压缩**已完成的旧轮与大型工具观察，仍保留原档案和回读 ID；**灰度压缩**已解决问题与已交付回答的解释文字，只进入短摘录，用户确认的长期约束和未完成事项必须写入笔记，关键引用则由 evidence_id 指向原文。历史摘要是有界导航，不得当作证据。工作区指标对比压缩前后的本地估算 Token、字符、稳定前缀和动态尾部。该估值不是服务实耗。

0.7.3 的 `attempt_usage.prompt_cache.requests` 逐模型响应记录服务端缓存 hit/miss Token、比例和 usage 状态；轮次汇总只对已知请求按输入 Token 加权，缺缓存字段的请求计为未知。`tool_schema_sha256` 与 `prompt_layout_version` 用来区分不同请求布局。DeepSeek 缓存由服务端 best effort 管理，稳定前缀只能提高复用机会，不能保证命中。实际调用的 input Token 来自服务 usage；压缩前的 token 数无法从已发送请求中直接得知，因此本地压缩率只作为估算指标，质量仍需用保真标注样本做压缩/不压缩对照。

read_evidence 可取回正文窗口；recall_conversation 查找历史问答。研究笔记帮助保存当前目标，但模型写入的笔记本身不是已经验证的事实。

## 预算

默认每轮 60 次搜索、60 次模型调用和 200 次工具处理，单次输出32768、轮累计200万、会话累计1000万 Token。操作仍检查 Schema 和范围；额度不足暂停，终端 /budget add 追加后自动恢复原 turn_id，待执行工具不丢失。/resume 本身不增加额度。

请求前预留估算输入加最大输出。派发前失败会撤销预留。已派发却没有完整用量时记为 `unknown`，保留估算。已收到完整 usage 时按实结算，即使随后解析工具参数失败也保留用量。旧会话从已有 AI 消息导入已知 usage 并去重，不能还原以前缺失的消耗。

输入窗口默认262144，以本地近似计数包含消息、工具Schema和推理，预留输出与4096余量。JSON 感知观察压缩、整轮移出、有界历史索引只影响模型视图；完整档案保留。当前轮仍超限会暂停，允许调整context后续接。它不是精确计费或跨服务精确一次保证。压缩是否保住任务效果，还需用标注的追问、用户纠正和必需 evidence_id 做质量对照；工程用例通过不等于回答质量已证实。

练习：复述“用户改方向”和“恢复未完成请求”的区别。为什么只检查最近 AIMessage 后的 ToolMessage？为什么服务端成功后仍可能重发？

源码：[papertrail/graph.py · run_graph](../../papertrail/graph.py#L1275)、[papertrail/sessions.py · SessionStore.acquire](../../papertrail/sessions.py#L84)、[papertrail/context.py · build_context](../../papertrail/context.py#L216)。

## DeepSeek 接入与截断边界

create_chat_model 返回继承自 LangChain ChatDeepSeek 的适配类。默认开启思考；reasoning_content 保存在 AIMessage.additional_kwargs 中，随消息和原生图检查点保存。工具请求回传这些历史字段。旧非思考记录使用空字段，不构造不存在的推理。

finish_reason=length 时，模型节点保存 partial_response、计入用量并以 incomplete/paused 交回用户。部分工具 JSON 不执行，也不作为完整 AIMessage 放入下一次工具队列。/resume 重试该模型步骤，仍受原轮次数预算约束。成功后向图状态显式写入 partial_response=None；仅从 Python 字典 pop 不足以清空 LangGraph 已有通道值。

详见 [DeepSeek 接入说明](../DeepSeek接入与思考模式.md) 与 [上下文和预算](../终端会话与上下文管理.md)。本地 Token 估算包含 Schema/推理并预留输出，5百万字符是后备阈值；服务 usage 负责实际结算，未知消耗保留估算。

## 两次读取可以一起发，写笔记为什么要等待

比较两篇论文时，可以同时读取 A 和 B。若下一步要根据两篇论文修改笔记，必须等结果回来。[预检与组批](../../papertrail/graph.py)限制连续、互不重复的本地读取，按剩余额度分批，默认最多 4 项。可能触发向量服务的检索、全文、页面图片、网络请求、上下文修改和回答提交继续逐项执行。

按剩余工具和搜索次数预检整批，[_parallel_reads](../../papertrail/graph.py#L753) 再逐项复核授权、记账并发出请求。`tool_started` 可能先于授权复核，看到开始提示时仍可能是零次派发。回执按提议顺序归并。断连时先提交成功项，恢复仅补未提交的读取。进程若在批次收齐前退出，未提交的读取可能重做。写入独立执行，避免重复副作用。终端开启工具显示时会显示当前并行读取数。

会话与任务库仅初始化阶段按需切换 WAL。[open_sqlite](../../papertrail/storage.py#L10) 对首次切换的锁冲突限时重试。消息档案比较同一会话、租约和范围下的已提交快照，只为新消息及变化的消息计算归档哈希。待提交编辑事件在事务成功后清空。固定范围内的原文回读按字符分页，本轮显式回读窗口不会被立刻再次截短。
