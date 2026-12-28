# LangGraph 与 LangChain 开发指南

当前版本使用 LangGraph 实际执行会话，LangChain 统一模型、消息与工具。持续科研协作是图上的模型/工具循环；模型根据当前问题选择动作。

## 当前职责

| 组件 | 当前代码与职责 |
| --- | --- |
| LangGraph | graph.py：ResearchState、StateGraph、Runtime、条件边与检查点 |
| LangChain | model.py：create_chat_model / ChatDeepSeek；messages：AIMessage/ToolMessage；MCP：StructuredTool |
| MCP | mcp_client.py 与两个 server：发现工具 Schema、跨进程调用 |
| 业务存储 | sessions.py：执行租约、最新观察、完整问答档案与证据 |
| 业务约束 | tools.py：工具范围、预算、引用和研究笔记；responses.py：回答契约 |
| 应用入口 | runtime.py 同时供桌面任务和 CLI 使用 |

## 从已编译图生成的结构

以下图来自 build_research_graph(...).get_graph().draw_mermaid()，对应当前注册节点和边：

```mermaid
---
config:
  flowchart:
    curve: linear
---
graph TD;
	__start__([<p>__start__</p>]):::first
	dispatch(dispatch)
	model(model)
	tools(tools)
	verify(verify)
	pause(pause)
	__end__([<p>__end__</p>]):::last
	__start__ --> dispatch;
	dispatch -.-> __end__;
	dispatch -.-> model;
	dispatch -.-> pause;
	dispatch -.-> tools;
	dispatch -.-> verify;
	model --> dispatch;
	tools --> dispatch;
	verify -.-> __end__;
	verify -. &nbsp;research&nbsp; .-> model;
	verify -.-> pause;
	pause --> __end__;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc
```

dispatch 优先路由已提交 answer_draft 到 verify，再处理尚未完成的工具请求与预算。model 执行研究模型；tools 每步处理一项操作或一批独立本地读取；verify 检查完整草稿；pause 保存预算耗尽结果。

ask_user 改为 awaiting_user；respond 只暂存草稿，由 verify 决定交付或退回。verify 通过后到 END；失败时 research 条件边返回 model，模型可补查工具或直接修订后重新 respond。需要更多预算时走 pause。research 是边的标签，实际模型节点仍名为 model。

ToolExecutor.execute 暂存 respond 参数，verify_response 读取当前及同范围归档证据并调用 responses。校验失败不删事实正文、不返回残缺的最终答案。verify 将具体问题写成唯一的 respond ToolMessage，并保存 verification.draft。相邻同批次提议先取消；工具是否重新调用由修订模型决定。恢复时 dispatch 能识别待校验草稿，避免重提已提交 respond。

## 状态与资源

ResearchState 只保存可序列化数据。模型、MCP 连接、业务存储句柄、trace 与回调通过 ResearchContext 和 LangGraph Runtime 注入，不能放入检查点。

消息仍采用 LangChain 的 AIMessage、HumanMessage、ToolMessage 协议，持久化时转换为字典。图对 messages 使用整份视图替换，以支持范围切换和整轮裁剪；旧消息完整档案在业务存储中。

## 持久化和恢复

graph_checkpoints.sqlite3 由 AsyncSqliteSaver 管理；durability=sync 在推进前等待检查点落盘。每个用户轮次的图 thread_id=应用会话ID:turn_id，同一轮的多次恢复使用同一个图线程。

sessions.sqlite3 同时保存最新业务提交和 owner 租约。一次工具成功时，业务观察先提交，随后 LangGraph 保存节点检查点；这两个提交有间隙。恢复先加载最新业务观察，用 aupdate_state(..., as_node="dispatch") 对齐检查点，再 ainvoke(None) 继续，避免重做已提交的工具。

外部成功但本地业务提交尚未完成的窗口仍可能重发请求，不承诺跨服务精确一次。节点异常、取消、图恢复、检查点 ID 和实际图定义均可在 trace 中定位。

## 添加一个能力

1. 外部工具在 mcp_server.py 或 scholarly_server.py 注册，客户端自动发现并包装为 StructuredTool。
2. 在 tools.py 补齐范围约束；搜索工具加入 SEARCH_TOOLS，在线工具加入 ONLINE_TOOLS。执行时通过 StructuredTool.ainvoke 进入 MCP。
3. 模型通过 bind_tools 收到同一份工具 Schema。修改返回对象后，核对 evidence 捕获和 responses 的证据边界。
4. 确需独立执行阶段时，在 graph.py 注册节点与边；在 ResearchContext.step 内提交业务状态。为新状态字段补齐 ResearchState 与 runtime 初始化。
5. 用失败恢复和真实协议测试核对行为；需要共享给桌面和 CLI 的能力放在 runtime 下层。

模型统一从 model.py 的 create_chat_model 构造。当前使用 LangChain 的 ChatDeepSeek；PaperTrailDeepSeek 只补齐历史 reasoning_content 回传，输出参数使用 max_tokens。思考默认开启，细节见 [接入说明](DeepSeek接入与思考模式.md)。

## 当前版本维护

遵循 [AGENTS.md](../AGENTS.md)：失效源码、测试、旧交付包和说明移入 Windows 回收站；不创建旧实现副本。学习报告原地更新。用户原文、配置、数据库与研究记录不按过时代码清理。

本地桌面入口由 Python 与 WebView2 启动，尚未打包独立 exe。桌面端与终端共用 `runtime.run_question`、会话 ID、预算和检查点：桌面 API 使用 SessionStore 读取近期会话并恢复历史；terminal.py 则提供直接输入、命令和可视化运行输出。独立网站仍暂缓。

## 验证

2026-11-25 当前 0.7.3 完整离线回归 133/133 通过，150.874 秒；受控异常恢复 17/17 通过，36.675 秒。覆盖稳定前缀/动态尾部布局、压缩前后估值、provider cache usage 逐请求记录与加权汇总，并确认缺失用量标 unknown。测试使用本地协议和替身，没有调用真实聊天、Embedding 或 QASPER，因此不代表上下文质量或缓存命中率已经改善。0.7.2 的 131 项、99.801 秒及 0.7.1 的 125 项属于历史验证；QASPER 真实评测另见[评测记录](评测.md)。

官方接口依据：[Graph API](https://docs.langchain.com/oss/python/langgraph/graph-api)、[Persistence](https://docs.langchain.com/oss/python/langgraph/persistence)、[ChatDeepSeek](https://docs.langchain.com/oss/python/integrations/chat/deepseek)。本项目实际锁定版本见 requirements.lock.txt。
