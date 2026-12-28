# ScholarQA-CS：20题并行评测

> 历史记录：下文原命令使用 Pro 裁判。当前项目只允许 Flash，该历史命令会被拒绝；如需重新评测，请用 Flash 并创建新输出目录。

用户在观察到Token消耗后，将原100题改为20题，并要求加速。本轮固定使用原任务顺序的前20题；不按得分挑选样本，也不把这20题称为官方测试划分。

原100题批次已停止，已完成的两题和中断中的第三题记录保留。新的20题批次从原批次复用2题，并从相同协议的先导记录复用另一题，共3题；其余17题在新会话独立执行。中断题没有完成的记录不冒充正常回答，也没有从总消耗中抹去。

## 并行的实际实现

入口仍为 `run.py evaluate --suite scholarqa`，增加 `--workers 4`：

1. 调度器最多同时启动4个指定解释器子进程，每个子进程只处理一题。
2. 每题拥有独立资料库、会话、模型包装器、账本、评分文件和日志。
3. 子进程复用现有LangGraph、LangChain与MCP执行链路；生成与裁判逻辑未换成简化替身。
4. 研究与裁判的调用可以并行；对同一外部文献服务的网络连接共享限流。

当前生成适配器使用模块级模型工厂替换。如果直接在同一Python进程里并发调用多个 `generate_case`，这些替换可能交叉影响模型与账本。因此本轮选择进程隔离，没有把串行循环简单替换为同进程 `gather`。

## 共享限流与内容隔离

批次为子进程设置 `PAPERTRAIL_SCHOLARLY_RATE_DIR`，并由MCP启动器显式传递到文献服务。该目录只共享请求时钟、连接互斥和时隙日志，**不共享各题的论文缓存、工具观测或评分标签**。

- arXiv请求间隔3.1秒，并限制同一时间只有一个连接。
- Crossref沿用项目1.1秒间隔，同样按提供方串行化连接。
- 不同提供方可以同时工作；模型推理、数据库操作和评分可继续并行。
- 时钟在请求开始前持久化；连接锁与时钟分开，取消请求时释放互斥，仍保留已预留时隙。

arXiv公开要求其传统API总体不超过每3秒一次请求、一次只使用一个连接，适用于调用者控制的全部机器，因此不能让四个进程各自独立请求。[官方API使用条款](https://info.arxiv.org/help/api/tou.html)

共享目录中的 `clock.sqlite3/request_slots` 保存PID、来源及开始/结束时间，便于从实际数据复核有无连接重叠。未配置共享目录时，现有串行入口沿用原来的逐资料目录限流。

## 预算、复用和恢复

`--token-budget` 与 `--cost-budget` 在并行入口中仍表示**整批新增调用的累计上限**。调度器在发起新题前预留额度，每题最多预留400万评测Token；完成后释放未使用的额度。单题实际仍沿用项目原有32K单次输出、每轮200万Token、模型60轮等设置，没有为了提速缩小研究预算。

复用要求冻结数据、生成模型、裁判模型、生成参数和评分版本一致，并保存来源配置、生成和评分文件的指纹。原来源的源码指纹也保留：复用结果并非由新并行代码重新生成，不能混淆其来源。

汇总报告分别提供复用数、本批新增Token、未知用量预留与有效质量分母。未知请求不会当成零费用，复用实验的历史账本也不会被重复计入本批新增消耗。

同一批次有进程锁，不能同时重复启动相同输出目录。已有完整题目在恢复时跳过；失败与中断记录保留。新建 `STOP_AFTER_CURRENT` 文件会停止继续取题，等待在途任务结束后保存状态，避免因普通停止请求直接掐断所有在途模型。

## 实际命令

原实验使用 Pro 裁判，旧命令仅供追溯。当前复跑使用 Flash 裁判和独立输出目录，可能产生 API 费用。

```text
& 'D:\Scoop\apps\anaconda3\current\App\envs\yolov8\python.exe' '.\run.py' evaluate --suite scholarqa --allow-api --split all --limit 20 --workers 4 --judge-model deepseek-v4-pro --timeout 900 --token-budget 30000000 --cost-budget 120 --reuse-from 'outputs/evaluations/scholarqa-cs/full-100-20261204' --reuse-from 'outputs/evaluations/scholarqa-cs/pilot-score-final' --output 'outputs/evaluations/scholarqa-cs/batch-20-parallel-20261205'
```

```powershell
& 'D:\Scoop\apps\anaconda3\current\App\envs\yolov8\python.exe' '.\run.py' evaluate --suite scholarqa --allow-api --split all --limit 20 --workers 4 --judge-model deepseek-flash --timeout 900 --token-budget 30000000 --cost-budget 120 --reuse-from 'outputs/evaluations/scholarqa-cs/full-100-20261204' --reuse-from 'outputs/evaluations/scholarqa-cs/pilot-score-final' --output 'outputs/evaluations/scholarqa-cs/batch-20-parallel-20261205-flash'
```

输出位于 `outputs/evaluations/scholarqa-cs/batch-20-parallel-20261205/`：

| 文件或目录 | 内容 |
| --- | --- |
| config.json | 固定20题ID、来源、进程数、参数与源码指纹 |
| outcomes.jsonl | 每题实际生成/评分结果、来源或子进程退出情况 |
| generations.jsonl / scores.jsonl | 汇总的实际生成与评分记录 |
| cases/题目ID | 新执行题目的独立结果、库与worker.log |
| request-rate/clock.sqlite3 | 跨进程的真实请求时隙 |
| summary.json / report.md | 完成分母、质量指标、新增用量与总耗时 |

## 验证与证据边界

2026-12-05完整离线回归 **163/163通过，105.065秒**；针对性36项通过，是全量套件子集，不相加计数。新增用例检查进程池上限、隔离目录、预算不足不发起收费任务、完整结果复用、恢复不重复执行、取消释放限流，以及三个真实子进程的连接互斥和请求间隔。日志 `.runtime/scholarqa-parallel-full-tests-20261205.log`。

本批已于2026-12-05结束：20题中17题生成完整答案、16题评分完成；3题生成失败，1题裁判失败。新增5,640,803个服务报告Token，批次耗时1613.18秒；复用3题的历史消耗未计入新增数。逐题结果、失败定位、缓存统计及人工复核入口见[结果报告](ScholarQA20题结果与人工复核.md)。已有先导和复用结果不能称为本批17题新执行的成功。只报告实际并行度和总耗时；没有重复跑同一批串行对照，因此不宣称精确四倍加速。

质量指标继续使用[原协议](ScholarQA补充评测.md)：专家要点覆盖、结构化事实/分析的引用语义支持与出处锚点。message全文事实支撑未测，模型裁判仍非独立人工验收。

源码：[批次调度](../../evaluation/scholarqa_batch.py)、[单题执行](../../evaluation/scholarqa_run.py)、[共享限流](../../papertrail/scholarly.py)、[MCP环境传递](../../papertrail/mcp_client.py)。
