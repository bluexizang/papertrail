# Harness 运行记录

执行与状态契约见 [架构](架构.md)，验收与研究质量区分见 [评测](评测.md)。

每个用户轮次可以包含多个执行尝试。输出在 outputs/会话ID/runs/运行ID，其中 trace.json 为完整快照、events.jsonl 为追加事件、answer.md 为本次结果。会话根 trace.json 提供最近运行入口。

记录实际模型消息、工具 Schema、执行参数、返回内容、拒绝原因、候选排序、引用校验、公开流、计数和异常栈。资料原文属于研究数据，脱敏 Key 不等于可公开分享全文。运行记录包含服务返回的 reasoning_content，不含服务未返回的内部推理，也不保证云端逐字确定性回放。

终端直接消费真实事件，以独立推理/工具块和 Markdown 回答展示；桌面端通过同一 SSE 通道展示运行进度，并从会话档案读取历史、推理、工具调用/结果和 Token 预算。trace 同时包含 context.built、budget.paused、实际用量、额度快照和暂停原因；会话累计账本在 SQLite 中。队列任务结束不意味着会话结束，session_status 可为 awaiting_user。
