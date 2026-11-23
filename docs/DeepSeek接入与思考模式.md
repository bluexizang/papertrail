# DeepSeek 接入与思考模式

当前模型通过 LangChain 的 langchain-deepseek 1.1.1 接入，LangGraph 继续管理会话节点和检查点。

## 默认配置

DEEPSEEK_THINKING 默认为 true，MAX_OUTPUT_TOKENS 为 32768。将前者设为 false 可关闭思考；已有 .env 不覆盖。终端 chat 中可用 /thinking 查看状态、/thinking off 关闭、/thinking on 开启，命令只影响该进程的后续请求。

```powershell
& 'D:\Scoop\apps\anaconda3\current\App\envs\yolov8\python.exe' 'D:\projectsgit\实习项目2\run.py' chat --thread research
```

思考和最终生成共同使用模型的生成预算；单次输出上限不是整轮累计 Token 上限。当前每轮累计 200 万、会话累计 1000 万 Token，另有 60 次模型、60 次搜索和 200 次工具后备限制；不足先暂停，允许追加同轮继续。详见 [终端与额度说明](终端会话与上下文管理.md)。

## 参数与字段

create_chat_model 构造 PaperTrailDeepSeek，它继承 LangChain 的 ChatDeepSeek。专用适配器发送 max_tokens，避免通用 OpenAI 适配器将参数改成 max_completion_tokens。开启思考时省略不生效的 temperature；关闭时使用 0。

1. 服务通过 reasoning_content 返回推理片段，invoke_model 发出 model_reasoning_delta 事件。
2. 终端以独立块显示服务实际返回的推理，默认完整保留，支持 /thinking full/brief/hide；实时视图结束后可滚动阅读。公开回复用 Markdown，工具单独显示，不构造未返回的推理。
3. AIMessage.additional_kwargs 保存完整 reasoning_content，经消息序列化写入业务状态和 LangGraph 检查点。
4. 绑定工具的下一次请求需要回传历史 reasoning_content。当前集成包负责接收，但没有补回历史字段，因此 PaperTrailDeepSeek 仅在请求序列化处补齐该协议要求。
5. 旧非思考消息没有可回传内容时使用空字符串，不编造以前的推理。

trace 保存请求参数摘要、reasoning_replay_count、model.reasoning_delta 和模型完整返回。reasoning_replay_count 是回传了该字段的 assistant 消息数，包含空字段。SDK 摘要不是服务端逐字 HTTP 日志；实际 HTTP 报文由协议测试另行检查。

## 输出截断

服务返回 finish_reason=length 时，记录原始响应、推理和用量，状态为 paused，结果 kind=incomplete，trace 状态为 incomplete。截断消息不进入待执行工具队列，不能因局部 JSON 恰好能解析就执行 respond 或其他工具。

片段保存于 partial_response 与本次 trace，可展示的正文明确标为未完成、尚未核验。调整输出要求或思考开关后，/resume 重新请求该模型步骤；这不增加已经耗尽的调用预算，也不是自动接续半份 JSON。成功完成后清空当前 partial_response，原始失败运行仍保留。

完整历史、输入规划、累计账本与终端排版已在当前版本接通；显示关闭不删除推理，也不改变工具历史回传要求。

## 验证依据

tests/test_model.py 使用真实 LangChain、OpenAI SDK 和 HTTP 替身验证 max_tokens=32768、默认思考、SSE 推理、工具历史回传、缓存命中用量、截断信号和终端开关。test_harness.py 验证截断工具提议不执行、原始片段持久化和原生图恢复。

真实服务验收仅使用空笔记和合成问题，不检索或发送用户论文。正式配置为 32768，验收临时限制为 2048；两轮报告用量 5305、2976，验证预算续接、思考流与历史回传，没有验证真实 32K 长答案或科研质量。元数据见 [学习报告证据](实习学习报告/证据清单.json)。

官方接口依据：[DeepSeek 思考模式](https://api-docs.deepseek.com/guides/thinking_mode/)、[Chat Completions 参数](https://api-docs.deepseek.com/api/create-chat-completion/)。
