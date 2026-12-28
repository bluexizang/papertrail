# ScholarQA-CS 补充评测：多论文研究与引用支持

> 历史记录：下文原命令使用 Pro 裁判。当前项目只允许 Flash，该历史命令会被拒绝；如需重新评测，请用 Flash 并创建新输出目录。

本项属于第3/15项的补充改造。用户选择 ScholarQA 后授权接入；没有据此推进其他尚未逐项讨论的实验。QASPER 保留为单篇阅读诊断，ScholarQA-CS 用于多论文综合研究，两者分别报告。

## 1. 实际接入的数据

官方来源：[AkariAsai/ScholarQABench](https://github.com/AkariAsai/ScholarQABench)，固定提交 `95e6fc52b0a8a0ce0a74956029991e3bb00c38b9`。

- `test_configs_snippets.json` 有 **110份专家标注、100个不同问题**。其中10个问题有两份标注，不能算成110道独立题目。
- 所有标注都保留；同一问题只执行一次，评分时分别应用每位专家的评分要点。
- 原始标注文件 SHA256：`61cd2d82c0a4bf2a4a474a033c61311f927ecb7a0bfe31fcf4570f3333dce830`，代码固定检查该指纹。
- 本地种子42将问题分成dev 30题、test 70题；这不是官方划分，也不保证不同问题的研究主题或相关论文互不重叠。
- 数据采用ODC-BY 1.0；组成材料保留各自许可。原始标注与README留在 `.runtime/evaluation-sources/scholarqa-cs/`，不导入用户论文库。

准备后的默认目录为 `outputs/evaluations/scholarqa-cs/dataset/`：

| 文件 | 内容 | 使用者 |
| --- | --- | --- |
| tasks.jsonl | id、question、task_type、split | 执行端读取的公开任务 |
| labels.jsonl | 每题对应的全部专家标注、评分条目与权重、专家参考摘录 | 评分器 |
| manifest.json | 来源提交、许可、文件哈希、划分与标注数 | 数据校验和复现 |

专家参考摘录不等于完整可检索的论文语料。候选文献需要独立提供或由Agent自行检索；不能用专家引用列表替模型筛出相关论文。

## 2. 执行链路与金标隔离

```text
tasks.jsonl → research_prompt → runtime.run_question
                              → 真实LangGraph、LangChain与MCP工具
                              → 完整回答、实际证据、执行trace
                              → generations.jsonl（先落盘）

labels.jsonl ──────────────────→ score_synthesis
generations.jsonl ─────────────→ 内容评分、引用语义评分
                              → judge_requests.jsonl / scores.jsonl
                              → summary.json / summary.csv / report.md
```

每题创建独立会话和资料库，数据位于该次评测输出的 `cases/题目ID/`；不复用用户数据库，也不让后一题继承前一题导入的文献。完整trace由现有Runtime保存在 `outputs/会话ID/runs/运行ID/trace.json`，生成记录保存其路径。

两种资料模式：

- **combined，默认**：从独立库开始，使用现有arXiv/Crossref文献搜索、元数据、arXiv下载、导入及本地原文阅读。可以额外提供候选语料。无需Tavily密钥。评测适配器在工具发现和执行两处屏蔽泛网页工具，避免直接访问网上的题目、评分要点与答案页面。因此这是开放文献服务评测，不是任意互联网网页检索验收。
- **local**：必须显式提供独立候选文献目录；只在这些PDF/TXT/Markdown内研究。所有候选论文都传入Runtime，不能再只取 `paper_ids[0]`。记录候选原文件哈希，恢复时必须一致。

2026-12-05另增加显式 `--allow-web-search`，允许在combined模式开放通用网页工具；这需要本机配置可用的Tavily后端，默认不影响上述文献服务模式。[ICL过拟合网页单题评测](ICL过拟合网页单题评测.md)首次试跑曾暂停；修复阻断点后原会话恢复与评分完成：覆盖40%、结构化结论支持84.62%、锚点100%。原暂停记录保留，本次未重跑校验套件。

研究输入要求英文综合回答，文献事实放入facts，推论放入analyses；message用于引导与局限。评分读取完整结构，不再只取message。执行端没有收到专家评分要点、参考摘录或标准答案。

在线来源会发生变化，原始专家要点形成于2024年；今天能取得的论文可能晚于标注日期。评测保存实际取得的原文和URL，但不把今天的结果与旧排行榜当成完全同条件比较。

## 3. 保留少量有用指标

### 专家内容覆盖 rubric_content_coverage

裁判对每条专家要点给出0（缺失/错误）、0.5（部分）、1（覆盖），必须附理由；正分还必须指出回答内容块的ID。程序事先为message段落、facts、analyses等分配M/F/D等不同前缀的稳定ID，保留字段位置和完整原文，再按裁判选中的ID回填回答。裁判不能通过自由生成“原句”混入别处的文字。

专家评分要点与权重用于内容覆盖；专家参考摘录完整保留在labels中，但**不发送给内容裁判**，以降低“把参考摘录当成候选回答”的混淆风险。当前协议为criteria_only、评分版本 `papertrail-scholarqa-judge-v5`，不是官方综合评分。

对专家a的内容条目归一化：

\[
C_a=\frac{\sum_i w_{a,i}s_{a,i}}{\sum_i w_{a,i}},\qquad
C=\frac{1}{|A|}\sum_{a\in A}C_a.
\]

两位专家各占一份权重，不能因某位专家的条目总权重较大就主导问题得分。此指标没有混入官方长度、文体等评分项，**不是官方综合分**。

### 引用支持 structured_claim_support_rate

先从真实回答提取facts与analyses，并回读执行时取得的证据：

1. 核对chunk_id存在，事实摘录确为原文；记入citation_anchor_rate。
2. 裁判判断引用是否支持整条结论，包括数字、适用范围、比较与因果；支持判定必须选择该结论实际取得的来源chunk_id。程序校验来源ID，再回填执行时的原文/摘录及哈希，不信任裁判自由生成的来源文字。
3. 缺少出处的结构化结论仍保留在分母；没有结构化结论时支撑率记为N/A，不记为100%。

原文写5%、回答写10%，即使摘录逐字匹配，语义仍应不支持；回归测试专门覆盖此区别。

这只衡量**结构化事实和分析**。message正文没有进行完整的事实断言抽取与语义支撑评分；其实际内容块ID保存在 `unverified_message_unit_ids`，便于后续回读。不能把结构化支撑率称为全文正确率。试跑中的自动游离断言提取不稳定，最终没有把它作为质量指标保留。研究假设不当成已证实事实计分。另记 `cited_source_id_count`，它是不同paper_id数量，没有做跨来源的DOI/作品级去重，不能单凭该数证明引用了多少篇不同论文。

### 完成、异常与消耗

生成完成、生成失败、未完成、待运行、评分完成、评分失败分别报告。每个质量指标附实际有效题数；失败与缺失值不会被默默补成好成绩。

`ledger.json`区分Agent和裁判请求，保存实际服务用量；未返回usage的请求保留预留并阻止继续收费。费用只报告保守上界，不冒充实际账单。现有预算包装器已改为按实际单次输出上限预留，不能继续只预留4096 Token而实际允许32768。

生成模型默认沿用项目配置，裁判可用 `--judge-model` 单独指定。默认裁判与生成模型相同时会显式标记；即使用不同模型也不等于人工验收。裁判若返回缺项或不存在的ID，只给一次结构修订机会；原始响应与修订都记录，持续失败仍记为评分失败。所有评分请求、原始响应和逐条理由保存在独立评测结果中，人工复核状态保持pending。

## 4. 运行与中断恢复

只准备公开数据，不调用聊天或Embedding：

```powershell
& 'D:\Scoop\apps\anaconda3\current\App\envs\yolov8\python.exe' '.\run.py' evaluate --suite scholarqa --prepare
```

小规模在线真实运行：

原实验使用 Pro 裁判，旧命令仅供追溯。当前复跑使用 Flash 裁判和独立输出目录，可能产生 API 费用。

```text
& 'D:\Scoop\apps\anaconda3\current\App\envs\yolov8\python.exe' '.\run.py' evaluate --suite scholarqa --allow-api --split dev --limit 2 --judge-model deepseek-v4-pro --timeout 900 --output 'outputs/evaluations/scholarqa-cs/pilot-20261204'
```

```powershell
& 'D:\Scoop\apps\anaconda3\current\App\envs\yolov8\python.exe' '.\run.py' evaluate --suite scholarqa --allow-api --split dev --limit 2 --judge-model deepseek-flash --timeout 900 --output 'outputs/evaluations/scholarqa-cs/pilot-20261204-flash'
```

本地多篇文献模式，下面路径由使用者换成自己的独立候选目录：

```powershell
& 'D:\Scoop\apps\anaconda3\current\App\envs\yolov8\python.exe' '.\run.py' evaluate --suite scholarqa --allow-api --source-mode local --corpus 'D:\research-corpus' --split dev --limit 2 --timeout 900 --output 'outputs/evaluations/scholarqa-cs/local-run'
```

不加 `--limit` 时执行所选划分全部题目；`--split all` 才是全部100题。现阶段默认累计上限2000万Token、费用保守上界50美元，可通过 `--token-budget`、`--cost-budget` 覆盖；每题仍使用项目本身的模型轮次、搜索和工具额度，默认单题总超时900秒。Embedding关闭，候选文献使用关键词索引。

恢复时重用完全相同命令和输出目录：

- 已保存生成但尚未评分：直接读生成结果继续评分，不再调用Agent。
- 已保存评分：不重复评分。
- 生成失败、未完成或评分失败：保留失败记录，不无痕重试；修正原因后使用新输出目录。
- 配置、源码、题目、标注或候选文件变化：拒绝混入同一次实验。
- 未知usage：停止新的收费调用，保留账本；不能假定中断没有费用。

这属于评测样本的恢复；正在运行的Agent仍使用原有LangGraph/SessionStore恢复机制。本适配器没有实现断电后逐个裁判请求的幂等重放。

评分实现修改后，可显式复用已经冻结的回答，在新目录重新评分：

原实验使用 Pro 裁判，旧命令仅供追溯。当前复跑使用 Flash 裁判和独立输出目录，可能产生 API 费用。

```text
& 'D:\Scoop\apps\anaconda3\current\App\envs\yolov8\python.exe' '.\run.py' evaluate --suite scholarqa --allow-api --split dev --limit 2 --judge-model deepseek-v4-pro --timeout 900 --score-from 'outputs/evaluations/scholarqa-cs/pilot-20261204' --output 'outputs/evaluations/scholarqa-cs/pilot-score-final'
```

```powershell
& 'D:\Scoop\apps\anaconda3\current\App\envs\yolov8\python.exe' '.\run.py' evaluate --suite scholarqa --allow-api --split dev --limit 2 --judge-model deepseek-flash --timeout 900 --score-from 'outputs/evaluations/scholarqa-cs/pilot-20261204' --output 'outputs/evaluations/scholarqa-cs/pilot-score-final-flash'
```

程序核对来源实验使用同一冻结数据，保存原配置、生成文件及生成源码指纹，不改写原实验；本次账本只记录新增裁判调用，原来的Agent用量仍在原实验。生成过程与新评分代码分别留有来源，不能声称旧回答是由新代码重新生成的。返回JSON的run_status为incomplete/usage_unknown时，CLI返回非零退出码。

## 5. 本轮实际验收

数据冻结已完成：100个问题、110份标注、本地dev/test为30/70。初次全量回归153项通过；随后按真实试跑发现的问题修订评分协议，最终验收结果在下文列出。合成回归不算公开题目上的模型成绩。

真实试跑的前两题均完成研究，但旧评分方式暴露两类问题：裁判改写Markdown导致逐字锚点误拒；更严重的是将专家参考摘录误认作候选回答。早期失败保留在 `pilot-20261204`、`pilot-score-v2`、`pilot-score-v3` 的评分记录中，未覆盖。最终采用criteria_only与回答/来源ID，另外明确message未完整核验，不保留不稳定的辅助质量估计。旧评分失败不能归因于研究Agent失败。

最终离线全量回归 **157/157通过，100.668秒**。新增17项包括回答ID/来源ID、专家标注隔离、多篇候选范围、数字矛盾、评分有限修订、数据篡改、复用生成记录、恢复不重复请求、无引用不记满分、未经请求的裁判字段不能替代指标等。Ruff 0.14.9对本轮涉及的7个Python文件检查通过；没有新增生产依赖。

真实执行为本地dev顺序中的前两题，模型 `deepseek-flash`、保留项目32K输出与思考设置；裁判 `deepseek-v4-pro`、关闭思考。初始研究运行在 `outputs/evaluations/scholarqa-cs/pilot-20261204/`，最终独立评分在 `outputs/evaluations/scholarqa-cs/pilot-score-final/`。

| 公开问题概要 | 研究完成 | 专家要点覆盖 | 结构化结论支持 | 来源/摘录锚点 |
| --- | --- | ---: | ---: | ---: |
| 不同Q&A形式澄清用户意图并构造复杂提示词 | 是 | 80.00% | 25/27，92.59% | 100% |
| LLM是否应用于数据库schema matching及其效果 | 是 | 68.18% | 17/17，100% | 100% |

上述为**模型裁判估计**，不是人工确认的正确率。两题的要点覆盖逐题均值74.09%；结构化支撑率逐题均值96.30%，这是宏平均，非按44条结论数加权。message完整事实支撑未测；独立人工/专家语义复核pending。样本只有2题，**未执行100题全量，也不能据此推出整体能力提升**。

一个有用的失败案例：第一题的定位与逐字摘录全部通过，但裁判仍标出两条分析支撑不足，涉及“只有某些工作连接两种能力”“整个领域分成两类”“七类问答格式及其成本假设”等宽泛归纳。实际取得的少数论文例子不足以自动证明这些领域级总结。这类问题无法靠出处存在检查或单篇短问答F1充分发现。

两题研究Agent实际服务用量694,961 Token。最终裁判新增60,323 Token、10个请求，用量未知请求0；前期失败与调试调用不隐去，所有阶段合计911,246 Token、66个请求，均保存在各自ledger中。未读取实际服务账单，报告中的美元数仅为保守上界。

重新执行完全相同的最终评分命令后，生成、评分、评分请求、账本和原失败记录共7个文件的指纹均未变化，API请求数保持10。核对结果见 `pilot-score-final/resume_check.json`；证明的是已完成样本不会重复请求，不是断电场景下所有外部副作用均幂等。

## 6. 源码阅读顺序

1. [scholarqa.py](../../evaluation/scholarqa.py)：冻结、分离任务/标注、保留双专家版本、构造无金标输入。
2. [scholarqa_run.py](../../evaluation/scholarqa_run.py)：真实Agent执行、资料范围、隔离、两阶段保存与报告。
3. [scholarqa_scoring.py](../../evaluation/scholarqa_scoring.py)：内容评分、出处检查、语义评分与裁判锚点验证。
4. [live.py](../../evaluation/live.py)：共用请求预算预留与usage结算。
5. [test_scholarqa.py](../../tests/test_scholarqa.py)：多论文、金标隔离、数字矛盾、正文未核验边界、冻结哈希与恢复回归。
