# rag-hybrid-retrieval-qa

自己写的一套文档问答系统。语料是 5 份 Python / Django / Vue 的中文文档（584 篇，切成 16,869 个 chunk），
检索走 BM25 + 向量两路召回、RRF 融合、cross-encoder 重排，生成带 `[n]` 引用，前端是多轮 + 流式的单页。

现在在往 Personal Agent 方向改：在原来的检索链路上面加 Planner / Retriever / Executor / Critic 四个角色，
先拆问题、多路检索，再由 Critic 判断证据够不够、要不要返工。计划写在
[PLAN_PERSONAL_AGENT.md](PLAN_PERSONAL_AGENT.md)，step12–17 已完成（多 Agent 评测 + 五类失败归因已实测）。
原单 Agent 链路和评测口径保持不动；多 Agent 是并列的新入口，单独报数。

## 现状

| 模块 | 状态 | 说明 |
| --- | --- | --- |
| 语料管道 | 可用 | 584 篇 → 16,869 chunk；支持 HTML / Markdown / reStructuredText；按 `<section>` 标题树切，chunk 带 `title_path` |
| BM25 | 可用 | 手写倒排索引，单次 0.4~0.8 ms |
| 向量 | 可用 | `bge-base-zh-v1.5` + numpy 暴力内积（16,869 × 768）；另有可选 HNSW 后端 |
| 检索（`rrf_rerank`） | 可用 | Recall@5 0.7278，节级 0.7819；MRR 0.5696 |
| 生成与引用校验 | 可用 | 引用命中 0.6759（chunk）/ 0.7778（节级）；引用合法率 0.9630 |
| 拒答 | 可用 | 负样本 12/12 拒答；正样本真误拒 0（正样本拒答的 12 条都是检索没捞到 gold） |
| HTTP + 网页 | 可用 | FastAPI + SSE；启动约 18 s，首正文 1.4~2.8 s，端到端 6~8 s |
| MySQL 业务层 | 可用 | 5 张表（会话 / 消息 / 文档 / chunk / 问答日志），不参与检索 |
| 多 Agent 升级 | 可用 | 四角色 + 返工闭环（`src/agent/`，step12–14）+ CLI `scripts/ask_agent.py`（step15）+ 120 题对照评测（step16）+ 五类失败归因（step17）；同模型实测见 experiments.md |

评测只有一个口径：`data/eval/qa.jsonl` 的 120 题（108 正 + 12 负，116 条 gold，分 concept / howto / identifier / symptom 四类）。
生成模型是百炼 `qwen4-max`，温度 0.25；逐轮实验记录在 [experiments.md](experiments.md)。

两个口径说明：

- 引用命中看「模型引用的块里有没有 gold」；节级是「和 gold 在同一小节」就算。两个都报，差值就是切分打散的那部分。
- 拒答判定是「文档中未涉及」出现在答案开头 60 字内，不要求零引用（模型经常拒答后再补一句材料里其实有什么）。

## 链路

```text
多源文档（HTML / Markdown / reStructuredText）
  └─ 清洗切分：BeautifulSoup + 正则去噪 + <section> 递归
       ├─ BM25 倒排（jieba）         ─┐
       └─ 向量表（bge-base-zh-v1.5）  ─┴─ RRF 融合（每路取 50 条）
            └─ bge-reranker-base 重排 → Top-5
                 └─ 上下文拼装（6000 token 预算、同小节合并、多轮前文）
                      └─ qwen4-max 生成 + 引用校验
                           └─ FastAPI + SSE + 单页 web
```

多 Agent 升级后的链路（step13 起逐步接上）：

```text
问题 → Planner（子问题 + 检索式）→ Retriever（多路检索、去重证据池）
     → Executor（拼 prompt、生成带 [n] 的草稿）→ Critic（规则 + LLM 评审）
     → pass 出终稿 / rework 补查或重答（最多 2 轮）/ refuse 走固定拒答
```

## 快速开始（PowerShell）

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt

# torch 不要直接 pip install torch：PyPI 上 Windows 轮子是 CPU-only，装完不报错、只是慢十倍
pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128

python scripts\check_env.py    # 设备 / 输出维度 / 自洽性 / 语义区分度，四项全过才算环境就位
```

模型权重默认下载到 `models/hf`（已 gitignore），走 `HF_ENDPOINT=https://hf-mirror.com`。

### 检索与问答

```powershell
python scripts\search.py                                # 交互检索：:k 10 改条数，:tok 分词预览，:q 退出
python scripts\search.py "SESSION_COOKIE_DOMAIN 不生效" -k 3   # 查一条就退出

python scripts\ask.py "DEBUG 改成 False 之后报 DisallowedHost 怎么回事"   # 检索 → 拼装 → 生成
python scripts\ask.py "..." --prompt                                   # 顺便打印拼好的 prompt

python scripts\serve.py --port 8000                     # 网页问答，启动约 18 秒
```

### 评测

```powershell
python scripts\eval.py --mode rrf_rerank                   # 检索层：Recall@5 / MRR / 延迟
python scripts\eval_gen.py --limit 5                       # 生成层：先试 5 题
python scripts\eval_gen.py --only neg                      # 只跑 12 条负样本看拒答
python scripts\eval_gen.py --save tmp\gen.jsonl            # 存逐题明细，换口径可离线重算

python scripts\eval_agent.py --limit 6 --only neg          # 多 Agent 冒烟（先 6 条负样本）
python scripts\eval_agent.py --out-dir runs\agent_eval\120 # 120 题对照评测（vs 单 Agent 基线）
python scripts\eval_agent.py --out-dir runs\agent_eval\120 --resume   # 中断后续跑
```

`eval_agent.py` 的判分口径与 `eval_gen.py` 一致，额外报过程指标（平均轮数 / 返工题占比 /
LLM 调用次数 / 耗时中位 / verdict 分布 / Planner fallback / 超轮）；结果目录下有
`results.jsonl`（逐题，可续跑）、`traces/<qid>.jsonl`、`summary.json`、`summary.md`
（含「多 Agent vs 单 Agent 基线」对照表；子集运行标「不比较」，只有 108 正 + 12 负全集才逐项比）。
2026-12-29 已用 `deepseek-v4.1-flash-1214` 跑完 120 题（同模型另跑了单 Agent 对照）：多 Agent
引用命中 0.5463、同模型单 Agent 0.6574（-11.1 pp），token 4.35×；逐题归因见下（完整表在 experiments.md）。

```powershell
python scripts\attribute_failures.py --run-dir runs\agent_eval\120 --out-dir runs\agent_eval\120
python scripts\attribute_failures.py --run-dir runs\agent_eval\single_120_ds1214   # 无轨迹目录自动降级
```

`attribute_failures.py` 读 `results.jsonl` + `traces/`（不调模型），按五类输出计数与 qid 列表：
检索未召回 / 重排挤落 / 切分打散 / 引用编造 / 拒答偏差。除了可重叠的多标签计数，还给一份互斥主轴
（每条失败题只归一类），结果目录下写 `attribute.json` / `attribute.md`。

### Planner（step12）

```powershell
python -m src.agent.planner "Django 的 SESSION_COOKIE_AGE 和 CSRF_COOKIE_AGE 默认值分别是多少？"
python -m src.agent.planner "..." --json --show-raw    # 看 JSON 输出和模型原始输出
```

### 多 Agent 问答（step15）

```powershell
python scripts\ask_agent.py "DEBUG 改成 False 之后报 DisallowedHost 怎么回事"
python scripts\ask_agent.py "..." --max-rounds 2 --show-trace   # 同时打印原始轨迹事件
python scripts\ask_agent.py "如何用 Rust 写一个 web 服务"       # 语料外，应走拒答
```

输出五段：计划（子问题 + 检索式）→ 证据池（入池块数 / token / 去重）→ 过程（每轮草稿与
Critic 裁决）→ 终稿 + 引用来源 → 统计（verdict / 轮数 / LLM 调用次数 / 耗时）。
轨迹落在 `runs/agent/<时间戳>.jsonl`（不入库），`--no-trace` 可关闭。
生成失败（例如额度用尽 403）时终稿标 `[生成失败]`、`verdict=exhausted`，退出码为 1，不冒充拒答。

### 多 Agent 协作（Planner / Retriever / Executor / Critic）

四个角色各管一段，编排在 `src/agent/orchestrator.py`，`max_rounds=2` 是硬上限：

| 角色 | 文件 | 输入 → 输出 | 关键约束 |
| --- | --- | --- | --- |
| Planner | `src/agent/planner.py` | 问题（+ 历史）→ `Plan(sub_questions, queries≤4)` | 严格 JSON；解析失败重试 1 次，再失败退化为 `queries=[原问题]`（`fallback=True`），链路不断 |
| Retriever | `src/agent/retriever.py` | `Plan.queries` → 去重证据池 `EvidencePool` | 按 chunk_id 去重取最高分，上限 8 条 / 4000 token，重复 query 记 `skipped`；复用的是 `rrf_rerank` 那套检索器 |
| Executor | `src/agent/executor.py` | 证据池 + 原问题（+ 上轮评审意见）→ 草稿 `Answer` | 复用 `generate(asm)` 与引用校验、拒答口径，不另起一套 |
| Critic | `src/agent/critic.py` | 草稿 + 材料 → `pass / rework / refuse` | 规则层（非法引用、生成失败）一票 `rework`，优先于模型层；模型层严格 JSON，失败重试 1 次后按规则层降级 |

编排循环：`Planner → Retriever → (Executor → Critic) × ≤2`。`rework` 且给了 `new_queries` 先回
Retriever 补查再重写；`refuse` 走固定 `REFUSAL_MARK`；两轮仍 `rework` 记 `exhausted`——
带非法引用或生成失败时保守拒答/留空，其余交草稿并把遗留 issues 写进 `alert`。
每一步都写进 `RunTrace`（`planner / retriever / executor / critic / final` 事件），轨迹落 JSONL，
CLI、评测、归因共用同一份格式。

实测与归因（2026-12-29，`deepseek-v4.1-flash-1214`，详见 [experiments.md](experiments.md)）：
同模型单 Agent 对照下多 Agent 目前**没有收益**（引用命中 -11.1 pp、真误拒 +6、token 4.35×），
主因是 Critic 过度返工（`exhausted` 61/120）；五类归因主轴里检索未召回 27、重排挤落 14、
拒答偏差 5、引用编造 2、未归类 1（正样本未命中 49 题）。这组数字照实写，不美化。

服务端接入：`serve.py` 的 `GET/POST /agent` 把同一条 `Orchestrator.run` 的轨迹事件实时推成
SSE（`Orchestrator.run(..., on_event=cb)` 回调，后台线程 + queue 转发），不重复加载模型。

### MySQL 数据层

```powershell
python scripts\import_corpus.py              # 建库建表 + 导入（已导入的只写新文档）
python scripts\import_corpus.py --verify     # 校验库与 corpus.jsonl 逐字段一致
python scripts\export_corpus.py --verify     # 反向校验
python scripts\export_corpus.py              # 从库导出回 corpus.jsonl（按 vector_row 排序）
python scripts\check_incremental.py          # 增量自检：塞一篇临时假文档，确认只入库它
```

连接配置在 `.env` 的 `MYSQL_*` 五项。MySQL 不可用时检索和问答照常，只是不记会话和日志
（`/health` 的 `db` 为 `false`）。生成、改写、Planner 共用 `.env` 里的
`LLM_API_KEY` / `LLM_BASE_URL` / `LLM_MODEL` 三个变量。

## HTTP 接口

`scripts/serve.py` 起的服务一共四个单 Agent 口 + 两个多 Agent 口：

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| `GET` | `/ask?q=&n=&thinking=` | SSE 单轮，给 `EventSource` / curl 用 |
| `POST` | `/ask` | SSE 多轮，body 带 `history` |
| `GET` | `/agent?q=&n=&max_rounds=` | SSE 多 Agent 单轮：`planner` → `retriever` → (`executor` → `critic`)* → `final`（step18） |
| `POST` | `/agent` | SSE 多 Agent 多轮，body 带 `history` / `n` / `max_rounds`（1~4，默认 2） |
| `GET` | `/corpus` | 知识库画像：源、篇数、话题、示例问题 |
| `GET` | `/health` | 探针，含启动耗时和 db 状态 |

单 Agent（`/ask`）SSE 事件顺序固定：`sources` → `thinking` → `delta` → `done`，出错走 `error`。
收到 `done` 客户端要主动断开，否则浏览器会自动重连、白跑一次生成。

多 Agent（`/agent`）不走流式正文，事件名直接是角色名（`planner` / `retriever` / `executor` /
`critic` / `final`），每条 data 与 `runs/agent/` 的 JSONL 同构、额外带 `kind` 字段；
`final` 事件即终稿（`answer` / `citations` / `verdict` / `rounds` / `llm_calls` / `alert`），
链路异常折成 `error`（`stage=agent`）。复用服务启动时已加载的检索器与 ChunkStore，不额外占显存；
多 Agent 入口不写 MySQL 会话表（会话/日志仍归单 Agent 主路径）。

```powershell
# 多 Agent SSE 冒烟（curl 看事件流）
curl -N "http://127.0.0.1:8000/agent?q=DEBUG%20改成%20False%20后报%20DisallowedHost%20怎么回事"
```

## 目录

```text
data/
  raw/  urls/  manifest.jsonl   # 原始抓取与账本（raw 不入库）
  corpus.jsonl                  # 切好的 chunk 语料（不入库，可重建）
  eval/qa.jsonl                 # 120 题评测集（入库）
src/
  ingest/     crawl / parse / formats / layout
  retrieval/  bm25 / vector / vector_hnsw / fuse / rerank / rerank_api / rewrite
  generate/   context（拼装）/ answer（评测口径 + 引用校验）/ stream（线上流式）
  agent/      schema.py / planner.py / retriever.py / executor.py / critic.py / orchestrator.py
  db/         schema.sql / crud.py
web/index.html                  # 单页前端，原生 JS，没有构建链
scripts/                        # 入口：search / ask / serve / eval / eval_gen / import_corpus ...
models/                         # 模型权重与 HF 缓存（不入库，删了自动重下）
PLAN_PERSONAL_AGENT.md          # 多 Agent 升级计划（step12~17；step18 为服务端接入）
experiments.md                  # 实验记录
```

## 几个决定

**不引 LangChain。** BM25、RRF、切分都是手写的，链路上每一层都能单独测、单独换，评测也只有自己这一套 120 题。

**BM25 和向量都要。** 函数名、配置项、报错码这类查询，向量容易漂到近义概念上，BM25 兜住字面那一路。
融合用 RRF 是因为它只看名次，不用处理两路分数量纲不一致。

**切分不按字数硬切。** 顺着 `<section>` 递归，代码块不会被拦腰切断，每块都带 `title_path`。
单块上限 600 字，同一小节还是会被拆成几块，这部分靠拼装层的「同小节合并」补。

**MySQL 不参与检索。** 倒排是 pickle，向量是 (16869, 768) 的 float32 npy，放进 MySQL 只能当 BLOB 取出来再算，
比现在慢一个数量级。所以库只放业务数据（会话、消息、语料元数据、问答日志）。
`chunk.vector_row` 记每个 chunk 在向量表里的行号，DB 和 npy 靠它对齐。

**HNSW 后端。** 默认暴力内积，这个规模下几毫秒且结果精确。另有一个自研 HNSW 图索引
（`src/retrieval/vector_hnsw.py`，内核在独立仓库 `hnsw-ivfpq-vector-search`），
用 `--mode vector_hnsw` / `rrf_hnsw` 启用，接口和暴力路一致，实测召回代价小于 1.5%。

## 多 Agent 升级进度

计划在 [PLAN_PERSONAL_AGENT.md](PLAN_PERSONAL_AGENT.md)，一步一个验收：

| 步骤 | 内容 | 状态 |
| --- | --- | --- |
| step12 | 数据契约（Plan / Evidence / Critique / RunTrace）+ Planner（严格 JSON、重试一次、兜底） | 完成 |
| step13 | Retriever：多查询检索 + 去重证据池 | 完成 |
| step14 | Executor + Critic + 返工闭环 + JSONL 轨迹 | 完成 |
| step15 | CLI `scripts/ask_agent.py` | 完成 |
| step16 | 120 题对照评测（多 Agent vs 单 Agent 基线） | 完成（2026-12-29 实测，同模型对照 -11.1 pp，见 experiments.md） |
| step17 | 五类失败归因 `scripts/attribute_failures.py` + 文档 | 完成 |
| step18 | `serve.py` 多 Agent 模式（`GET/POST /agent` SSE）+ `Orchestrator.run(on_event=...)`（计划 step15 的可选项，提前落地） | 完成 |

改动的红线：不碰 `eval.py` / `eval_gen.py` 的基线口径；改 `context.py` 前先跑 `tmp/prompt_snapshot.py`
确认 5 条 prompt 的 sha256 不变；引用校验和拒答判定在 `answer.py` 与 `stream.py` 两边同步改。

## 已知问题

- `symptom` 类（「报错了怎么办」式提问）引用命中偏低：chunk 级 0.481，节级 0.704，落差来自同一小节的答案被切到别的块。
- q011 / q023 / q052 会编造不存在的编号，换模型仍然出现，是 prompt 约束不够硬。
- 温度 0.25 下同题重跑会翻结论（12 条里翻过 3 条），拒答率这类比例要多轮取均值。
