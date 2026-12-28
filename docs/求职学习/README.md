# PaperTrail 求职学习指南

**要写简历，先读 [PaperTrail 项目说明](PaperTrail项目.md)。** 开头三条适合同时投 Agent 和 Python 后端。按目标岗位替换后，挑一项数字讲清数据、对照和局限，再跑[现场演示](PaperTrail项目.md#现场演示)复述一个失败案例。

**遇到数字追问，打开[离线练习](PaperTrail数据追问.html)。** 第一题先切换论文范围，比较单题和多题，再试按论文统计。第二题对比前两条与前三条，第三题隐藏逐篇查目录。先说出图中变化，再展开参考口述。浏览器可直接打印成三页，每题一页。单独拷贝该文件即可使用。

**遇到排障追问，先看[为什么通过了回归还会查错库](PaperTrail项目.md#为什么通过了回归还会查错库)。** 分别沿会话重开和任务重放两条路径，核对 SQLite 中的选库字段和文献工具实参。再看[三组反例](../工程质量/会话范围与重试复核_20261228.md)，区分终端异常、选库条件丢失和本机规则误判。

[项目总图](https://papertrail-study-atlas.xiznagblue.chatgpt.site/#panorama)　·　[全部大图](https://papertrail-study-atlas.xiznagblue.chatgpt.site/#gallery)　·　[遮答白板](https://papertrail-study-atlas.xiznagblue.chatgpt.site/whiteboard.html)　·　[手机扫码](手机扫码.png)　·　[本机全景图](全景课堂/index.html)　·　[离线大图 PDF](全景课堂/PaperTrail-Atlas.pdf)

**面试前只有五分钟**，打开[双岗面试白板](https://papertrail-study-atlas.xiznagblue.chatgpt.site/whiteboard.html)，点“遮住答案”。用两分钟讲一次错误引文如何被退回，再用两分钟解释什么情况下旧回答会退出后续请求。最后一分钟揭开答案，找出自己漏掉的条件。[两页横版 PDF](https://papertrail-study-atlas.xiznagblue.chatgpt.site/PaperTrail-Whiteboard.pdf) 可以双面打印，六个二维码可跳转到相应大图或回放。本机也有[交互白板](全景课堂/whiteboard.html)与[白板 PDF](全景课堂/PaperTrail-Whiteboard.pdf)。

**先花三分钟看[项目总图](https://papertrail-study-atlas.xiznagblue.chatgpt.site/#panorama)。** 一行是一个面试问题。先讲项目全貌，然后按目标岗位走两行，最后用评测与决策解释数字能支持什么结论。手机上选择一行，再点“逐步讲解”。从专题返回时会停在原来的位置。

- **[Agent 开发](https://papertrail-study-atlas.xiznagblue.chatgpt.site/#panorama/6)**　从“模型为什么要再查一次”讲起。看第 2 行的取证、上下文、原文定位和回答核验，再看第 3 行的记忆与授权。最后解释手记改过以后，先前的预览能否继续发送。
- **[后端设计](https://papertrail-study-atlas.xiznagblue.chatgpt.site/#panorama/16)**　从“派发时谁有权写入”讲起。看第 4 行的存储、并行和恢复，再看第 5 行的故障与修正。最后解释断线后如何区分本地已提交和远端已完成。
- **[一份材料的去向](https://papertrail-study-atlas.xiznagblue.chatgpt.site/#panorama/31)**　沿第 7 行，先追一篇论文经过的三个库，再看模型实际收到了什么。最后只改一行日志，或只改一条人工意见，预测下一次追问能否看到旧回答。

**推荐从[一小时导览](https://papertrail-study-atlas.xiznagblue.chatgpt.site/#lesson/1)开始**。14 站把产品、Agent、后端和评测串在一起。最后合上图，在纸上画出一次请求，打开[两分钟面试白板](https://papertrail-study-atlas.xiznagblue.chatgpt.site/#board)核对。能解释一次错引如何被退回、一次撤权如何生效、一次断线怎样续跑，就可以换个案例自己讲。

**宿舍里用手机练两次**。打开[系统边界图](https://papertrail-study-atlas.xiznagblue.chatgpt.site/#boundary)，指出本地索引、云端模型、公开课三者分别能看到什么。再去[挑手记](https://papertrail-study-atlas.xiznagblue.chatgpt.site/#lab-picknotes/1)，先选第一条，再按 3、1 的顺序选，最后模拟确认前更正。用[逐格回读](https://papertrail-study-atlas.xiznagblue.chatgpt.site/#lab-checkcell/1)找出第二个 seed，解释判断正确还需要检查哪些对象和阶段。两组选择只在本页模拟，不发送到项目或模型。

**拿一个故障练两种讲法。** 打开[中断回读](https://papertrail-study-atlas.xiznagblue.chatgpt.site/#lab-archive/1)，试完两个开关的四种组合。Agent 岗说明为什么要看回读之后的下一包，后端岗解释单条消息先写完、整轮还没有更新时该信哪一份记录。最后核对[本机 8 个场景](../工程质量/中断归档回读_20261228.md)，区分两次来源失效和四次中断。再把[自由正文的出处提示](../工程质量/自由正文来源提示_20261228.md)与[正文冲突退回](https://papertrail-study-atlas.xiznagblue.chatgpt.site/#lab-answers/3)对照，说明警示和阻止交付各适用于什么情况。

**回到电脑后**，跟着[一小时源码实操](一小时源码实操.md)在隔离目录复跑 27 项检查。它以 `046dd9b` 为起点，随后新增的[派发前竞态](../工程质量/手记选择边界_20261228.md)和[实验单位误配](../工程质量/实验尺度核验_20261228.md)适合做第二轮追问。看完[挑选实录](手记挑选实录.md)，尝试解释为什么候选列齐 152 道却只有 71 道恰好匹配。

**被追问长期记忆时**，从[长期记忆图](https://papertrail-study-atlas.xiznagblue.chatgpt.site/#memory)画出记录、授权和模型输入。再对照[七类记忆实测](../工程质量/七类记忆行为复核_20261228.md)，分别举一个“本地可以回查、模型不能再用”和一个“已入库、仍需重新确认”的例子。追问到效果时，区分模型收到、答对和跨天保持三种证据。

**第一次准备面试**，先在[18 项能力地图](https://papertrail-study-atlas.xiznagblue.chatgpt.site/#landscape)找一条你能完整复述的路径。图墙和手机目录都能搜索，输入“判断版本”可直接打开[第 6 项](https://papertrail-study-atlas.xiznagblue.chatgpt.site/#landscape/6)。地址末尾的数字可以定位到节点或回放中的一步。书签只保存位置，口述记录仍留在当前浏览器。

想知道项目为什么值得做，先看[产品全景](https://papertrail-study-atlas.xiznagblue.chatgpt.site/#product)和[系统架构](https://papertrail-study-atlas.xiznagblue.chatgpt.site/#overview)。给自己一个目标，用 30 秒说明研究者遇到了什么困难、程序实际做了什么、结果还需要人判断哪一步。

**只有十分钟时**，打开[双岗协作](https://papertrail-study-atlas.xiznagblue.chatgpt.site/#handoff)，只看左列，用一分钟讲清如何把 21 轮的错引改回 12 轮。再沿右列解释会话、工具回执、租约与最终归档。点开[故障排查](https://papertrail-study-atlas.xiznagblue.chatgpt.site/#triage)的最后一行，说明断线为什么不一定要重发。余下时间练[跨论文比较](https://papertrail-study-atlas.xiznagblue.chatgpt.site/#lab-matrix)，说清哪些数字仍需人工回查。

**先做一遍[六步研究案例](https://papertrail-study-atlas.xiznagblue.chatgpt.site/#lab-case)**。在最后一步把种子 9 的候选 F1 从 80 调到 83，解释为何平均差从 0 变成 +1，研究者还要重新审查决策。[实测记录](研究判断案例.md)区分合成数值、产品动作和人工判断。

| 看哪一组图 | 先回答这个问题 |
| --- | --- |
| 01–04　[架构](https://papertrail-study-atlas.xiznagblue.chatgpt.site/#overview) · [产品](https://papertrail-study-atlas.xiznagblue.chatgpt.site/#product) · [研究全程](https://papertrail-study-atlas.xiznagblue.chatgpt.site/#case) · [源码地图](https://papertrail-study-atlas.xiznagblue.chatgpt.site/#code) | 谁使用它，怎么从问题追到决策，出错时看哪个入口？ |
| 05–09　[执行](https://papertrail-study-atlas.xiznagblue.chatgpt.site/#agent) · [检索](https://papertrail-study-atlas.xiznagblue.chatgpt.site/#retrieval) · [上下文](https://papertrail-study-atlas.xiznagblue.chatgpt.site/#context) · [记忆](https://papertrail-study-atlas.xiznagblue.chatgpt.site/#memory) · [来源](https://papertrail-study-atlas.xiznagblue.chatgpt.site/#lineage) | 答案引用了什么，压缩后如何重读，为什么证据还能失效？ |
| 10–14　[存储](https://papertrail-study-atlas.xiznagblue.chatgpt.site/#schema) · [工具并行](https://papertrail-study-atlas.xiznagblue.chatgpt.site/#parallel) · [恢复](https://papertrail-study-atlas.xiznagblue.chatgpt.site/#recovery) · [派发撤权](https://papertrail-study-atlas.xiznagblue.chatgpt.site/#dispatch) · [任务进度](https://papertrail-study-atlas.xiznagblue.chatgpt.site/#delivery) | 等待写锁时撤权如何处理，发生断线时哪些动作能补做？ |
| 15–16　[真实短答](https://papertrail-study-atlas.xiznagblue.chatgpt.site/#metrics) · [角色分工](https://papertrail-study-atlas.xiznagblue.chatgpt.site/#roles) | 找到更多原文是否能推出答案更准？ |
| 17–20　[双岗协作](https://papertrail-study-atlas.xiznagblue.chatgpt.site/#handoff) · [资料范围](https://papertrail-study-atlas.xiznagblue.chatgpt.site/#scope) · [跨论文比较](https://papertrail-study-atlas.xiznagblue.chatgpt.site/#matrix) · [故障排查](https://papertrail-study-atlas.xiznagblue.chatgpt.site/#triage) | 哪一步是模型提议，哪一步是后端保证？授权变动、人工纠错或断线时该查哪条记录？ |
| 21–24　[范围实测](https://papertrail-study-atlas.xiznagblue.chatgpt.site/#access) · [失效传播](https://papertrail-study-atlas.xiznagblue.chatgpt.site/#impact) · [回答核验](https://papertrail-study-atlas.xiznagblue.chatgpt.site/#answers) · [能力边界](https://papertrail-study-atlas.xiznagblue.chatgpt.site/#landscape) | 核对首条模型输入、工具派发和后续输入时，为什么不能把三处误放相加？已停用依据会影响哪些决定？ |
| 25–27　[评测分层](https://papertrail-study-atlas.xiznagblue.chatgpt.site/#scorecard) · [跨版本恢复](https://papertrail-study-atlas.xiznagblue.chatgpt.site/#resume) · [两分钟白板](https://papertrail-study-atlas.xiznagblue.chatgpt.site/#board) | 哪些数据来自首测，升级前已读取的资料会怎样约束续跑，面试时如何同时讲清 Agent 和后端？ |
| 28–30　[系统边界](https://papertrail-study-atlas.xiznagblue.chatgpt.site/#boundary) · [手记挑选](https://papertrail-study-atlas.xiznagblue.chatgpt.site/#picknotes) · [逐格回读](https://papertrail-study-atlas.xiznagblue.chatgpt.site/#checkcell) | 谁能看到请求，候选多了要多核对什么，同段出现两次的参数如何准确定位？ |
| 31–35　[数据全程](https://papertrail-study-atlas.xiznagblue.chatgpt.site/#flow) · [模型输入](https://papertrail-study-atlas.xiznagblue.chatgpt.site/#packet) · [七类记忆](https://papertrail-study-atlas.xiznagblue.chatgpt.site/#seven) · [实验更正](https://papertrail-study-atlas.xiznagblue.chatgpt.site/#runs) · [复核对照](https://papertrail-study-atlas.xiznagblue.chatgpt.site/#review) | 一段材料落在哪个库，何时进入模型请求，谁能改变它影响的判断？ |

### 用同一条证据串讲两个岗位

1. **先讲许可。** 在[范围回放第 3 步](https://papertrail-study-atlas.xiznagblue.chatgpt.site/#lab-access/3)说清要求排除历史的分母为什么只有 24。再讲清 [7 次首包误放](../工程质量/当轮范围二组首测_20261228.md)中 2 次还误读了新论文。它们是同一批题里的重叠错误。
2. **再讲回答。** 在[正文冲突第 3 步](https://papertrail-study-atlas.xiznagblue.chatgpt.site/#lab-answers/3)先遮住结果，解释为何原文和结构化事实都对，正文仍要退回。[九组定向输入](../工程质量/回答内部与并列归属_20261228.md)只核对交付规则，没有检验模型能否自主修复。
3. **最后讲状态。** 在[停用 A 的时刻](https://papertrail-study-atlas.xiznagblue.chatgpt.site/#lab-impact/2)画出两条路径。只修左路，J 为什么仍待复核？比较[父项目与分支的导出](../工程质量/判断导出与历史复核_20261228.md)，解释读事务、版本、权限与责任边界。三段练习使用各自的合成例子和独立分母。

### 用三次预判检查自己是否懂了长期记忆

1. **只修订手记，会覆盖测量值吗？** 在[实验更正](https://papertrail-study-atlas.xiznagblue.chatgpt.site/#runs)对照实验 A、B。手记修订后仍可查首次测量。另一组测试只改 A 的日志并确认停用，第 7 次和第 8 次请求仍可分别确认 B 和它的决策。回看[两组实验手记请求](../工程质量/实验手记请求实测_20261228.md)时先找编号和版本。
2. **正文没变，只改复核意见，会改变模型输入吗？** 做[三种复核情形](https://papertrail-study-atlas.xiznagblue.chatgpt.site/#lab-review/1)。先猜第一条请求，再看主动检索与按编号回读。对照[24 份脚本模型输入](../工程质量/人工复核请求实测_20261228.md)，分别说出保存意见和登记关系的作用。
3. **两次都写“数据版本未指定”，可以认定重试条件相同吗？** 看[失败手记的修复前后](../工程质量/失败重试版本核对_20261228.md)。即使显存够用，版本仍待核对。面试时分开讲本机提示、用户确认和最终送出的手记正文。

## 一小时双岗练习

| 用时 | 一边看，一边动手 | 合上页面后的检查 |
| --- | --- | --- |
| 5 分钟 | 沿总图各画一条提问、取证、交付路径 | 解释项目、会话、知识库怎样限制下一步 |
| 20 分钟 | 打开[执行回放](https://papertrail-study-atlas.xiznagblue.chatgpt.site/#lab-trace)，停在第 7 步，改看[引文反例](https://papertrail-study-atlas.xiznagblue.chatgpt.site/#lab-evidence)与[记忆授权](https://papertrail-study-atlas.xiznagblue.chatgpt.site/#lab-privacy) | 解释有原文为何仍会答错、什么情形可直接复用证据、撤回后要重新查哪些来源 |
| 20 分钟 | 按[数据模型](https://papertrail-study-atlas.xiznagblue.chatgpt.site/#schema)列出会话与轮次，再做[预算回放](https://papertrail-study-atlas.xiznagblue.chatgpt.site/#lab-budget)与[恢复推演](https://papertrail-study-atlas.xiznagblue.chatgpt.site/#recovery) | 用两线程各预留 80 的反例解释写事务，再回答断线时可重做什么 |
| 5 分钟 | 看[检索和模型结果](https://papertrail-study-atlas.xiznagblue.chatgpt.site/#metrics)，选一个投入下一轮的改进 | 说出对照、分母、失败样例及不能外推的结论 |
| 10 分钟 | 各选两道[口述题](https://papertrail-study-atlas.xiznagblue.chatgpt.site/#drill)，每次限时 40 秒，再做[情景自测](https://papertrail-study-atlas.xiznagblue.chatgpt.site/#quiz) | 从答案和追问中圈出一个自己无法复现的环节，回到源码验证 |

## 四个可以追问的工程场景

- [来源失效](https://papertrail-study-atlas.xiznagblue.chatgpt.site/#lab-lineage)。手记借用了模型回答。解除关系、原样改写、复制到分支，哪些动作仍然要等待复核？
- [派发撤权](https://papertrail-study-atlas.xiznagblue.chatgpt.site/#lab-dispatch)。第一个线程等待写锁，第二个线程撤权。听到“已开始”，怎样确认模型收到了几次请求？
- [进度断线](https://papertrail-study-atlas.xiznagblue.chatgpt.site/#lab-delivery)。先查进度还是先查终态？画出两个线程交错写入时，最后一条事件为什么会漏掉。
- [独立反查](https://papertrail-study-atlas.xiznagblue.chatgpt.site/#lab-roles)。两名规则角色共用同一个候选清单，哪几种情况会让反查根本没有读到反例？

## 两套材料怎么选

- **手机公开版**于 2026 年 12 月 28 日更新。1 张总图与 35 张可缩放专题图共 379 个可点选节点，按 7 条主线组织。另有 19 组共 106 步回放、18 道口述和 18 道情景题。手机上可双指放大，也可选“逐项阅读”。学习进度存在当前浏览器，换设备不自动同步。出门前可[下载 36 页横版图册](https://papertrail-study-atlas.xiznagblue.chatgpt.site/PaperTrail-Atlas.pdf)。
- **本机源码版**提供[13 章交互手册](PaperTrail面试图解.html)和[20 页 PDF](PaperTrail面试图解.pdf)。第 3 页看 10 步执行，第 7–10 页看存储与恢复，第 11–12 页看评测，第 13–16 页练口述，第 17–19 页做 10 题自测，末页扫码。HTML 能展开源码和打开项目内文件。[39 处源码摘录和四个本机入口](手册复核_20261228.md)均已核验，源码基线为 `7e1b26b`。重建时以当前工作区为准，`--revision` 只设置比较基线。行号变化后请按函数名定位。
- **实操记录**包括[一次真实执行](一次真实执行.md)、[引文反例](引文反例.md)、[记忆授权实录](记忆授权实录.md)、[后端并发实验](后端并发实验.md)、[队列故障隔离](../工程质量/队列故障隔离_20261228.md)和[口述训练](口述训练.md)。口述示例按实际贡献改写。能复现、能解释、亲自完成是三种不同的面试陈述。
- **验收依据**以[逐项复核表](../项目研发/原方案逐项复核.md)与[学习报告](../实习学习报告/README.md)为准。公开站只部署全景课堂的静态资源，不能访问主程序、模型接口或本地资料。不要把整个项目、本机源码版和运行记录部署到公网。

2026 年 12 月 28 日复核了公开第十一版。全新匿名浏览器以 390 像素触屏布局从总图往返 35 张专题图，核对 379 个节点的数量，点击 19 组回放的全部 106 步，走完 14 站并检查刷新后续学、搜索、9 个回放深链和 SVG 下载。另逐次操作遗漏、按序选择、混入无关项、修订拦截、刷新清空、两处同词定位、四种归档与来源组合，以及三种复核情形下的六个答案。两份 PDF 均与本机文件逐字节一致，未记录 JavaScript 错误。白板还检查了 17 处答案的切换与六个课堂跳转。本机另查 320 至 1440 像素六种宽度、键盘、练习与 36 页打印稿。PDF 的 36 条书签、35 个专题入口和 35 个返回链接逐一核对过目标。第五版曾有独立客户端直接取样式表返回 403，本次以浏览器真实加载结果为准。白板另查 320 至 1620 像素八种宽度，核实两页成稿、书签、六个二维码与六个链接的目标。宿舍网络、实体手机和纸质打印尚未实测。

## 两个适合面试现场演示的问题

1. **模型能看到什么？** 在本机终端试[提问前核对](提问前核对.md)，依次输入 `/access 继续上次复盘`、`/access /fresh 重新查论文` 和 `/access /only 只算 18 与 21 的差`。这三行只预判，去掉 `/access` 后才是正式提交。结合[三组实际请求](../工程质量/当轮范围三组复查_20261228.md)和[跨版本恢复](../工程质量/跨版本范围恢复_20261228.md)，说清同一限制在首条输入、工具和续跑中的作用。
2. **少打扰就说明找得更准吗？** 先读[未见主题首测](../工程质量/跨主题记忆v6首测_20261228.md)，再看[同题复算](../工程质量/跨主题记忆v6已见复查_20261228.md)。混合检索成对通过从 2/16 到 14/16，四次正例都为 38/48。先解释负例变化，再讨论怎样减少条件对照中的多带和漏带。

矩阵回放的数字可与[三次终端启动](../工程质量/跨论文矩阵终端_20261227.md)对照。本次重跑仍通过 24 项观察，记录在本机 `.runtime/matrix_workflow_tytpfx8f.json`。另在[第三批 48 篇公开论文](../工程质量/训练轮数第三组首测_20261228.md)上，各版填了 17 篇，24 篇应填，正确且有依据的都是 13 篇。面试时把 13/17 精确率和 13/24 召回率分开讲。

## 三类数字要分开

1. 合成 Cobalt 案例用脚本模型故意错引。图、MCP 和 SQLite 实际运行，10 个业务节点、19 个含调度节点、21 个同步检查点是同一轮的三种计数。
2. [本机量化模型短答](../工程质量/本机短答实测_20261227.md)同组 16 题上，普通检索与项目检索的证据可见数是 7 和 8，答案和引用联合命中是 4 和 3。取证改善不能直接换算成问答改善。
3. [Flash 同题试点](../工程质量/Flash同题对照_20261227.md)共 28 个真实首答。直给官方证据的联合命中为本机 8/16、Flash 10/16，合成记忆的协议原分为 3/12、6/12。事后兼容整数格式与受限生成的 12/12 是两次不同的诊断。真人长期随访和四组对照尚未完成。

## 本机复跑

从仓库根目录打开 PowerShell。前两条构建命令会刷新对应 PDF 和本机手册的内嵌数据，发布站点需要单独操作。只复核后端和 Agent 案例时运行最后一条命令。均使用本机依赖，不发送模型请求。

```powershell
$env:PYTHONUTF8 = '1'
$env:PYTHONPATH = "$PWD\.runtime\site-packages"
& 'D:\Scoop\apps\anaconda3\current\App\envs\yolov8\python.exe' -B -m scripts.build_study_atlas --qa-dir .runtime/atlas-qa
& 'D:\Scoop\apps\anaconda3\current\App\envs\yolov8\python.exe' -B -m scripts.build_interview_guide --revision HEAD --qa-dir .runtime/guide-qa --pdf
& 'D:\Scoop\apps\anaconda3\current\App\envs\yolov8\python.exe' -B -m unittest -v tests.test_interview_flow tests.test_interview_claims tests.test_interview_concurrency tests.test_interview_memory
```

生成器需要本机 Playwright、可用的 Chromium 或 Edge、pypdf，横版图册栅格检查还调用本机 pdftoppm。公开版 HTML 与本机手册日常阅读不依赖这些开发工具。
