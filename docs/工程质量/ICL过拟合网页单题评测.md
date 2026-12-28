# ICL过拟合：开启通用网页工具的单题评测

> 历史记录：下文原命令使用 Pro 裁判。当前项目只允许 Flash，该历史命令会被拒绝；如需重新评测，请用 Flash 并创建新输出目录。

2026-12-05，第3/15项。用户要求对“Describe what is known about overfitting in in-context learning.”重新进行一次评测，并开放通用网页检索。

**当前状态：已在原会话、原turn_id上恢复，完整答案和评分均已完成。** 本次修正远端工具错误分类、失败批次恢复方式和limit Schema；未重跑校验套件。首次暂停记录仍保留在下方。

## 本次改动

- `--allow-web-search`显式开放 `search_web`、`open_webpage`、`find_in_webpage`；不加该参数仍按原文献服务协议执行。
- 网页工具继续通过真实MCP与项目Runtime调用。网页模式保留本机Tavily配置，配置缺失则在创建收费模型前终止。
- 保留“不搜索评测答案”的提示；搜索结果中过滤已知ScholarQA仓库/标注路径，打开这些路径时返回错误反馈。此过滤不能保证覆盖所有答案转载或预训练污染。
- 配置记录网页开关、后端、可见工具范围和提示版本；网页模式有单独提示版本。并行子进程传递开关，文献模式结果不能混作网页模式结果复用。

当前没有改造项目的Tavily后端，也没有将Codex自身的检索结果注入待测Agent。

## 与原题保持一致的部分

题目ID：`scholarqa-cs-9b45e458e8c7eabe44f2`。

| 配置 | 本次计划 |
| --- | --- |
| 本地库 | 新建空库、新会话，不复用原答案 |
| 研究模型 | deepseek-flash，思考开启 |
| 输出上限 | 32768 Token |
| 模型/检索/工具上限 | 60 / 60 / 200 |
| 工作上下文 | 262144 Token |
| 轮次/会话Token预算 | 200万 / 1000万 |
| 单题评测账本上限 | 400万Token，费用上界15.84美元，与原并行worker预留相同 |
| 单题超时 | 900秒，模型请求120秒 |
| Embedding | 关闭，下载文献仍按关键词索引 |
| 裁判 | deepseek-v4-pro，原v5评分协议 |

区别为网页工具权限及对应提示说明。模型生成具有随机性、线上资料会变化，单题单次分数差不能证明稳定的因果提升。只有真实轨迹中出现网页调用及相应证据，才能报告其实际使用情况。

原题结果保留在20题批次：生成和评分均完成，要点覆盖50%、结构化结论支持75%、锚点100%。新的待执行请求、原分数、原trace路径与文件指纹已保存于请求清单（本地留存）。该文件不是已执行的config或评分结果。

## 此前阻塞与当前额度

已实测免Key入口：DuckDuckGo首次请求HTTP 200，但后续本题查询返回HTTP 202验证页；Bing RSS返回HTTP 200，但结果为词典或Instagram等明显无关内容；Brave返回HTTP 429验证页；Yahoo连接超时。这些结果不足以构成可靠网页检索。没有绕过验证，也没有把失败入口接入付费研究。

搜索服务的密钥由本机环境提供。预检搜索返回 3 个相关结果，用量字段报告 1 credit。首次抽取失败，随后使用公开论文的 HTML 正文完成抽取。正式研究未调用 Tavily。搜索与模型的计量分别记录，正文抽取的实际费用无法仅凭返回字段确认。

## 修复后续跑结果

完整回答、输入和逐条回执只在本机保存。下文保留结论和评测边界。

| 指标 | 原文献服务答案 | 修复后网页续跑 |
| --- | ---: | ---: |
| 专家要点覆盖 | 50% | 40% |
| 结构化结论引用支持 | 75% | 84.62% |
| 引用锚点有效 | 100% | 100% |

生成状态completed、会话ready、评分completed。恢复沿用原turn_id，没有重复生成旧研究步骤。续跑实际发起3次网页搜索、23次网页读取、2次页内查找；原资料库归档了22个正文快照。网页正文不等于全部是论文全文，回答区分了摘要页和实际全文。

续跑及评分约297.87秒；本次新增925,093个服务报告Token，连同此前暂停部分累计974,708 Token。裁判仍为原deepseek-v4-pro/v5协议，没有另找裁判重评。原自动分数和失败记录保留。

内容覆盖没有提升。裁判指出仍缺少传统过拟合的清晰定义、提示中示例多样性的缓解措施，以及ICL相对微调的过拟合风险优势说明。引用支持改善不等于全部需求覆盖改善；本次同时修改harness并断点续跑，不能把分数变化全部归因于开启网页。

实际修复：远端MCP执行错误单独使用ToolExecutionError，返回模型重新决策，不计入本地参数拒绝五次暂停；同批尚未执行请求补齐明确的未执行回执后交回模型；恢复no_progress暂停时先重新规划，不重放旧失败批次；search_papers的Schema明确limit为1–8，底层报错也明确范围。保持LangGraph/LangChain，原预算和引用校验机制继续使用。

按用户要求，本次不重跑全量、针对性或文档校验套件，直接以这道真实续跑保存行为和结果。此前165项通过属于网页开关阶段，不是本次恢复修复后的回归结论。

## 首次暂停记录（修复前）

| 项目 | 文献服务原批次 | 开放网页的本次试跑 |
| --- | ---: | ---: |
| 生成状态 | completed | incomplete，session_status=paused |
| 有效评分 | 有 | 无，裁判未启动 |
| 专家要点覆盖 | 50% | 缺失，不能填0 |
| 结构化结论支持 | 75% | 缺失，不能填0 |
| 网页工具实际尝试 | 0 | 0 |

本次研究持续约166.82秒，调用模型5次，服务报告49,615 Token，未知用量0。按账本统一价格上界估算0.1964754美元，不是实际账单。执行13次工具尝试：`search_papers` 6次、`get_metadata` 7次；10次被记为rejected。网页工具确实在传给模型的schema中，但实际调用为0，不能说本次已经测出网页研究的答案质量。

### 暂停发生在哪里

1. 两次 `search_papers` 请求使用 `limit=10`，而底层实现只接受1–8。对外schema未表达这一上下界，返回的错误也只说“检索词或条数不合法”，没有明确范围。
2. 后续arXiv请求失败：2次搜索报告HTTPStatusError，3次元数据请求明确返回HTTP 429，另3次元数据错误没有具体异常信息，不能擅自归因为超时。
3. 最后连续5次工具拒绝使 `execution_guard.consecutive_rejections=5`；图调度把状态设为paused。此时仍有1个待处理工具请求，本轮没有再进入模型节点组织替代检索。

因此本次观察到的是“参数契约不清楚、外部来源故障、连续失败保护相互作用，导致研究提前暂停”。不能据此判断DeepSeek的答案能力，也不能声称Tavily免费额度不足或网页检索没有帮助。

后续应优先讨论：schema明确参数上下界；区分参数错误与来源/网络错误；让来源故障以有界反馈返回模型，使它有机会改用网页或其他来源。本次保留原实现及单次结果，未把修改后的重试混入这次对照。

完整状态、原题分数、实际工具计数及逐项错误见对照记录（本地留存）。原始trace路径保存在该记录中；原20题批次结果未改写。

## 本次实际命令

原实验使用 Pro 裁判，旧命令仅供追溯。当前复跑使用 Flash 裁判和独立输出目录，可能产生 API 费用。

```text
& 'D:\Scoop\apps\anaconda3\current\App\envs\yolov8\python.exe' '.\run.py' evaluate --suite scholarqa --allow-api --split all --case-id scholarqa-cs-9b45e458e8c7eabe44f2 --limit 1 --source-mode combined --allow-web-search --judge-model deepseek-v4-pro --timeout 900 --token-budget 4000000 --cost-budget 15.84 --output '.\outputs\evaluations\scholarqa-cs\icl-overfitting-web-20261205'
```

```powershell
& 'D:\Scoop\apps\anaconda3\current\App\envs\yolov8\python.exe' '.\run.py' evaluate --suite scholarqa --allow-api --split all --case-id scholarqa-cs-9b45e458e8c7eabe44f2 --limit 1 --source-mode combined --allow-web-search --judge-model deepseek-flash --timeout 900 --token-budget 4000000 --cost-budget 15.84 --output '.\outputs\evaluations\scholarqa-cs\icl-overfitting-web-20261205-flash'
```

上面是本次实际使用的命令。原始研究轨迹、已有证据、暂停状态与账本均已保留；由于没有完成答案，不存在本次有效评分或裁判请求。再次执行同目录会保留已有incomplete记录，不会自动重新生成；不能把这个命令当作隐式重试。

已完成32项针对性离线检查，日志 `.runtime/scholarqa-web-focused-final-tests-20261205.log`；检查包括网页开关边界、已知答案路径过滤、缺配置时不创建收费模型、跨进程开关传递与不同协议禁止复用。网页开关阶段完整离线回归 **165/165通过，106.889秒**，日志 `.runtime/scholarqa-web-full-tests-20261205.log`；32项是全量子集，不相加计数。离线替身通过不代表Tavily已联网验证成功。

源码：[评测适配器](../../evaluation/scholarqa_run.py)、[研究提示](../../evaluation/scholarqa.py)、[批次传递与复用](../../evaluation/scholarqa_batch.py)、[CLI开关](../../papertrail/cli.py)。
