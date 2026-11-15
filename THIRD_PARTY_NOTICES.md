# 第三方来源

本项目自身代码采用根目录 MIT 许可证，Copyright (c) 2026 bluexizang。
上游源码快照和运行依赖继续遵循各自原有许可证。

研究工作流参考 LangChain Open Deep Research：

- 仓库：<https://github.com/langchain-ai/open_deep_research>
- 固定提交：`1b7d2e80db9faa586165c60e09096dbbfd483a64`
- 原始 MIT 许可证：`references/odr-1b7d2e8/LICENSE`
- 原始权利声明：Copyright (c) 2025 LangChain

本项目针对本地论文 RAG 重新实现入口、MCP 工具、引用校验与持久化流程，未将整个上游应用作为可运行交付。保留的源码快照不做原位修改。

运行依赖版本见 `requirements.lock.txt`，各自保留其许可证。公开演示论文的来源和版本见 `docs/演示语料.md`，论文版权与许可归相应作者和权利人。

桌面窗口使用 [pywebview](https://pywebview.flowrl.com/api/)（BSD 许可）与系统 Microsoft Edge WebView2。原始 PDF 页预览调用系统 Poppler 的 `pdftoppm`，没有把该二进制重新分发进源码包。各组件许可证由对应项目提供。
