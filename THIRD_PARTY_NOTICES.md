# 第三方许可

本项目采用根目录 MIT 许可证。研究工作流设计曾参考 LangChain Open Deep Research，原始 MIT 声明保存在 [许可文件](licenses/open-deep-research-MIT.txt)。当前执行入口为项目自身的会话 Harness。

运行依赖遵循各自许可证，当前版本和传递闭包见 requirements.lock.txt。pywebview 使用 BSD 许可；系统 WebView2 和 Poppler 由用户环境提供，没有重新分发到源码中。评测论文和用户导入文献的版权归相应权利人。

PDF 页面渲染使用 pypdfium2 和 PDFium，项目许可及依赖详见其发行包；扫描页 OCR 使用 RapidOCR ONNX Runtime 及其附带模型，模型权利归相应权利人。具体依赖版本见 requirements.txt 和 requirements.lock.txt。

QASPER 评测数据使用 CC BY 4.0，作者与数据说明见[原论文](https://aclanthology.org/2021.naacl-main.365/)。评测入口仅在运行时下载公开开发集，保存在项目 `.runtime/evaluation-sources/qasper/`，不会把标签导入 Agent 知识库。官方评分代码来自 [allenai/qasper-led-baseline](https://github.com/allenai/qasper-led-baseline)，采用 Apache-2.0；运行缓存保留该仓库 LICENSE、固定提交和文件哈希，源码中未复制其评分实现。

ScholarQA-CS 专家标注来自 OpenScholar 的 [AkariAsai/ScholarQABench](https://github.com/AkariAsai/ScholarQABench)，固定提交 `95e6fc52b0a8a0ce0a74956029991e3bb00c38b9`。聚合数据使用 ODC-BY 1.0，组成材料另依各自许可；缓存保留官方 README 中的许可与作者声明。运行时下载到 `.runtime/evaluation-sources/scholarqa-cs/`，冻结任务及完整专家标注留在忽略发布的 `outputs/evaluations/scholarqa-cs/`。本项目使用自行实现、明确标记的模型评分，没有复制官方评分代码，也不将自定义分数当作官方排行榜分数。
