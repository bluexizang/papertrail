# 第三方许可

本项目采用根目录 MIT 许可证。研究工作流设计曾参考 LangChain Open Deep Research，原始 MIT 声明保存在 [许可文件](licenses/open-deep-research-MIT.txt)。当前执行入口为项目自身的会话 Harness。

运行依赖遵循各自许可证，当前版本和传递闭包见 requirements.lock.txt。pywebview 使用 BSD 许可；系统 WebView2 和 Poppler 由用户环境提供，没有重新分发到源码中。评测论文和用户导入文献的版权归相应权利人。

QASPER 评测数据使用 CC BY 4.0，作者与数据说明见[原论文](https://aclanthology.org/2021.naacl-main.365/)。评测入口仅在运行时下载公开开发集，保存在项目 `.runtime/evaluation-sources/qasper/`，不会把标签导入 Agent 知识库。官方评分代码来自 [allenai/qasper-led-baseline](https://github.com/allenai/qasper-led-baseline)，采用 Apache-2.0；运行缓存保留该仓库 LICENSE、固定提交和文件哈希，源码中未复制其评分实现。
