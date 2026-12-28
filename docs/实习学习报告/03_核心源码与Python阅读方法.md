# 03｜核心源码与 Python 阅读方法

[学习入口](README.md) · [下一章](04_检索与引用算法详解.md)

## 一次只回答四个问题

谁调用这个函数？输入是什么？返回什么？会改变哪些外部状态？看懂这四项，再看每行细节。

以 run_question 为例：CLI 或队列调用它；输入是用户消息、会话和资料范围；返回会话状态及回答；它会更新 SQLite、调用模型与工具，并产生运行记录。

## 从入口开始

run.py 检查指定解释器并把 .runtime/site-packages 加入模块路径，随后进入 cli.main。延迟导入让项目私有依赖先准备好。直接绕过入口运行业务模块，可能得到不同的依赖环境。

阅读顺序建议：run.py → cli.py → terminal.py / desktop.py → web.py → static/app.js → runtime.py → graph.py → tools.py；之后分别下钻会话、上下文、模型和资料层。桌面与终端都把消息交给同一个 `run_question`，web.py 通过 `thread_id` 读写同一 `SessionStore`，并未维护第二套 Agent。

## 图状态与运行资源

ResearchState 是 TypedDict，包含消息、证据、笔记、范围、计数和结果。ResearchContext 是 dataclass，经 LangGraph Runtime 注入模型、MCP、SQLite 业务存储和事件回调。只有前者写入检查点，密钥和活动连接不属于图状态。

messages 按完整工作视图覆盖更新，不使用追加 reducer；这样切换范围或裁剪旧轮时不会把旧消息重新合并回来。其中的消息仍使用 LangChain 的序列化格式。

## 类型与校验

| 写法 | 当前用处 | 边界 |
| --- | --- | --- |
| list[str]、dict[str, Any] | 说明消息、证据和状态结构 | 注解本身不做运行时验证 |
| Protocol | 工具客户端的结构化接口 | 实际外部返回仍需检查 |
| frozen dataclass | 固定一次运行的配置 | 不代表所有输入都可信 |
| Pydantic BaseModel | 澄清、回答、假设和笔记字段 | 合法结构不等于语义正确 |
| JSON Schema | 外部工具参数契约 | 还需执行端检查资料范围和预算 |

业务状态以 JSON 保存，图检查点由 LangGraph 序列化保存；模型消息用 messages_to_dict / messages_from_dict 转换。不能直接把一个带网络连接的模型对象塞进数据库。

## 异步与资源

async def 定义协程，await 在等待外部结果时让出事件循环，并不意味着自动开启线程。同步 PDF 解析等工作通过 to_thread 接入后台服务。上下文管理器负责关闭 MCP 会话、子进程和数据库连接。

取消 await 不能强制停止正在写文件的线程，因此当前入库类任务开始写入后不接受强停。模型和研究任务可以取消，已提交的步骤与 trace 留下。

## 状态为什么分成几个层次

| 数据 | 保存地点 | 用途 |
| --- | --- | --- |
| 当前业务状态 | sessions 表 | 最新已提交观察、租约与工作上下文 |
| 图执行检查点 | graph_checkpoints.sqlite3 | LangGraph 节点快照、下一步与失败恢复 |
| 所有已开始轮次 | turns 表 | 包含运行/暂停/失败状态，完整当前轮消息与最终回答 |
| 会话元数据 | session_meta 表 | 标题、最近活动、额度和偏好 |
| 模型请求用量 | model_requests 表 | 请求预留、实际usage、未知用量标记 |
| 完整证据 | evidence 表 | 按会话/范围找回原文 |
| 运行过程 | trace / JSONL | 审计、故障定位与评测 |

桌面左侧“最近对话”取自 `/api/sessions`；打开后读取完整轮次与 `history_details`，按 Markdown 展示回答，并把保存的推理/工具消息转换成可展开时间线。会话偏好通过 `/api/sessions/{id}/preferences` 写入，因此终端下一轮也读取相同的思考开关。

当前工作上下文会受容量约束，档案和原始证据另行保存。这里需要区分“没有送进这次模型输入”与“已经删除”。

## 如何读执行循环

LangGraph 的 dispatch 条件边先检查尚未完成的工具请求。没有待执行请求、状态仍为 running 且预算足够时，才进入 model 构造上下文并调用模型；终态进入 END，预算不足进入 pause。收到普通文字可以结束本轮；tools 节点把连续独立读取分批执行，其他动作逐项处理，再回到 dispatch。

注意：每个 AIMessage 的工具 ID 只和它后面的 ToolMessage 配对；不同用户轮次可能重复出现相同的工具 ID，不能在整段历史里错误去重。

## 实验

读懂一个 read_paper 请求：找出它的 Schema、执行端 scope 检查、MCP 方法、实际数据库查询，以及证据如何提交。再找一次未通过的参数，解释错误如何回给模型。

源码：[papertrail/graph.py · run_graph](../../papertrail/graph.py#L1275)、[papertrail/tools.py · ToolExecutor.execute](../../papertrail/tools.py#L245)、[papertrail/mcp_client.py · LibraryClient.call](../../papertrail/mcp_client.py#L34)。

自测：Type Hints 能代替 Pydantic 吗？不能。await 等于多线程吗？不等于。持久状态可以直接包含 ClientSession 吗？不可以，它属于本次运行的资源。

## DeepSeek 接入与截断边界

create_chat_model 返回继承自 LangChain ChatDeepSeek 的适配类。默认开启思考；reasoning_content 保存在 AIMessage.additional_kwargs 中，随消息和原生图检查点保存。工具请求回传这些历史字段。旧非思考记录使用空字段，不构造不存在的推理。

finish_reason=length 时，模型节点保存 partial_response、计入用量并以 incomplete/paused 交回用户。部分工具 JSON 不执行，也不作为完整 AIMessage 放入下一次工具队列。/resume 重试该模型步骤，仍受原轮次数预算约束。成功后向图状态显式写入 partial_response=None；仅从 Python 字典 pop 不足以清空 LangGraph 已有通道值。

详见 [DeepSeek 接入说明](../DeepSeek接入与思考模式.md) 与 [上下文和预算](../终端会话与上下文管理.md)。本地 Token 估算包含 Schema/推理并预留输出，5百万字符是后备阈值；服务 usage 负责实际结算，未知消耗保留估算。

## 预算暂停怎样经过各层

terminal 的 /budget add → SessionStore.adjust_budget 持久化 → run_question(question=None) → 同 turn_id 图恢复 → model_node 重新构造上下文并预留 → 调用模型 → usage 结算。预算不足时不增加 model_rounds，也不发 API 请求；待执行工具由持久消息配对找回。终端没有另写一套 Agent 循环。
