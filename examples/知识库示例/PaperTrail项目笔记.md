# PaperTrail 项目笔记

这是本项目的工程说明示例，不是科研论文或研究结论。

聊天模型为 DeepSeek 的 deepseek-flash，通过云端 API 调用。
向量模型为阿里云百炼的 text-embedding-v4，使用 1024 维 float 向量。
每次 Embedding 请求最多发送十条文本，本地缓存相同向量空间中的结果。

本地负责 Agent、PDF 解析、关键词与向量检索、MCP 工具服务和研究记录。
LangGraph 管理研究流程与检查点，LangChain 提供模型、工具和切分接口。
