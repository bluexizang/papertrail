# PaperTrail｜证据驱动的科研文献研究助手：实习学习报告

**2026 年 12 月 28 日求职学习入口**　[公开项目总图](https://papertrail-study-atlas.xiznagblue.chatgpt.site/#panorama) · [36 页全景图册](../求职学习/全景课堂/PaperTrail-Atlas.pdf) · [双岗遮答白板](../求职学习/全景课堂/whiteboard.html) · [双面打印](../求职学习/全景课堂/PaperTrail-Whiteboard.pdf) · [本机源码版](../求职学习/PaperTrail面试图解.html) · [20 页手册](../求职学习/PaperTrail面试图解.pdf) · [当前 18 项复核](../项目研发/原方案逐项复核.md#最新逐项复核)

总图有 7 条路线和 35 张专题图。第一次读可以先从第 7 行的[数据全程](https://papertrail-study-atlas.xiznagblue.chatgpt.site/#flow)找到文献库、会话库和项目库，再看[模型输入](https://papertrail-study-atlas.xiznagblue.chatgpt.site/#packet)和[七类记忆](https://papertrail-study-atlas.xiznagblue.chatgpt.site/#seven)，用[复核对照](https://papertrail-study-atlas.xiznagblue.chatgpt.site/#lab-review/1)检验自己的判断。

应聘 [Agent 开发](https://papertrail-study-atlas.xiznagblue.chatgpt.site/#panorama/6)先走第 2、3 行，应聘[后端](https://papertrail-study-atlas.xiznagblue.chatgpt.site/#panorama/16)先走第 4、5 行。从[一小时导览](https://papertrail-study-atlas.xiznagblue.chatgpt.site/#lesson/1)进入，手机上试试[手记选择](https://papertrail-study-atlas.xiznagblue.chatgpt.site/#lab-picknotes/1)、[同词定位](https://papertrail-study-atlas.xiznagblue.chatgpt.site/#lab-checkcell/1)和[中断回读](https://papertrail-study-atlas.xiznagblue.chatgpt.site/#lab-archive/1)。电脑可按[一小时源码实操](../求职学习/一小时源码实操.md)复跑检查。先用[六步研究案例](../求职学习/研究判断案例.md)理解产品，再从[完整路线](../求职学习/README.md)选择 Agent 或后端方向。[本机源码版](../求职学习/手册复核_20261228.md)按 `7e1b26b` 核对了 39 处摘录。第 10 章补充了[手记挑选、撤权与中断回读](10_项目记录与证据快照.md#挑选手记与派发撤权)和矩阵单格复核。用[提问前核对](../求职学习/提问前核对.md)预演授权边界，再看[跨版本恢复](../工程质量/跨版本范围恢复_20261228.md)。离线回归见[进度](../项目研发/进度.md)，真实模型和长期使用证据另见[五项复算](../工程质量/长期记忆五项复算_20261228.md)。

[2026 年 12 月 21 日历史运行验收](../工程质量/运行验收_20261221.md)提供真实 MCP 调用、检索对照和历史回放。建议结合第 04、05、07 章阅读。

面向准备 Agent/RAG/Python 应用开发实习的学习者，按当前 0.8.0 实现组织。先读 01–03，再按兴趣拆开读工具、算法与可靠性。

- [01｜项目全景与实习能力地图](01_项目全景与实习能力地图.md)
- [02｜从真实任务理解完整执行链](02_从真实任务理解完整执行链.md)
- [03｜核心源码与Python阅读方法](03_核心源码与Python阅读方法.md)
- [04｜检索与引用算法详解](04_检索与引用算法详解.md)
- [05｜Agent_MCP与状态恢复](05_Agent_MCP与状态恢复.md)
- [06｜桌面分库与工程设计审计](06_桌面分库与工程设计审计.md)
- [07｜实操实验_评测与故障排查](07_实操实验_评测与故障排查.md)
- [08｜实习面试_简历与学习计划](08_实习面试_简历与学习计划.md)
- [09｜源码索引与证据清单](09_源码索引与证据清单.md)
- [10｜项目记录与证据快照](10_项目记录与证据快照.md)

每章配源码定位、练习或追问。配套 [学习实验](学习实验.py) 验证数值与引用例子；实验命令见第 07 章。

历史评测见[ScholarQA-CS 20题结果与模型复核](../工程质量/ScholarQA20题结果与人工复核.md)。重点学习完成率、需求覆盖、引用支撑与裁判可靠性如何分开观察；Codex已承担6项诊断复核与1题完整补评，原评分与二次判断分别保留，不作为人工金标。

桌面端与 `run.py chat` 共用 `runtime.run_question`、`SessionStore` 和 SQLite 会话 ID。桌面侧管理资料与阅读推理/工具时间线，终端侧支持相同历史、知识库选择、额度操作与追问；不是每个用户输入都要求先检索或生成报告。

本轮重点：跨桌面与终端的持续会话、Codex 式对话布局、折叠研究过程与按需展开、知识库/RAG 两层管理、arXiv 下载与分库入库、保留证据 ID 的上下文压缩、32K/200万/1000万三层额度和追加续接。先按 [终端指南](../终端会话与上下文管理.md) 或 [桌面分库说明](../桌面RAG分库说明.md) 实操，再读第 02、03、05、06 章追踪真实数据。

当前工程审查、真实实验与面试技术选型，请接着阅读[工程质量报告](../工程质量/README.md)。新增统一评测入口、同范围故障降级和循环保护的源码见第09章。
