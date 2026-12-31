# rag-hybrid-retrieval-qa

一套自己写的中文文档问答系统。语料是 5 份 Python / Django / Vue 文档，584 篇、16,869 个 chunk。
检索用 BM25 + 向量两路召回，RRF 融合，bge-reranker 重排；生成带 `[n]` 引用，前端单页、多轮、流式。
没有用 LangChain，各层都能单独跑、单独测。

在这条链路之上另做了一套多 Agent 入口（Planner / Retriever / Executor / Critic），
拆问题、多路检索、评审后决定是否返工。计划见 [PLAN_PERSONAL_AGENT.md](PLAN_PERSONAL_AGENT.md)，
step12–18 已做完。多 Agent 和原来的单 Agent 是两条并列入口，评测数字分开报。

## 能跑到什么程度

单 Agent 基线（`qwen4-max`，120 题 = 108 正 + 12 负）：

| | |
| --- | --- |
| 检索 Recall@5 / 节级 | 0.7278 / 0.7819 |
| 引用命中 chunk / 节级 | 0.6759 / 0.7778 |
| 引用合法率 | 0.9630 |
| 负样本拒答 / 正样本真误拒 | 12/12 / 0 |
| 端到端延迟中位 | 约 8 s（启动约 18 s，首正文 1.4~2.8 s） |

多 Agent 2026-12-29 用 `deepseek-v4.1-flash-1214` 跑了同模型对照，结果不理想：
引用命中 0.5463，同模型单 Agent 是 0.6574（-11.1 pp），真误拒 6→12，token 4.35×。
五类归因和三条待改的地方写在 [experiments.md](experiments.md)。数字不好看，先记着。

评测口径只有 `data/eval/qa.jsonl` 这 120 题：108 正 + 12 负，116 条 gold，
分 concept / howto / identifier / symptom 四类。两个指标：
引用命中看模型引用的块里有没有 gold，节级是和 gold 同小节就算，差值即切分打散的部分；
拒答看「文档中未涉及」是否出现在答案开头 60 字内，不要求零引用。

## 链路

```text
多源文档 → 清洗切分（按 <section> 标题树递归）
  ├─ BM25 倒排（jieba）        ─┐
  └─ 向量表（bge-base-zh-v1.5） ─┴─ RRF 融合（各取 50 条）
       → bge-reranker-base 重排 → Top-5
       → 拼装（6000 token 预算、同小节合并、带多轮前文）
       → qwen4-max 生成 + 引用校验
       → FastAPI + SSE + 单页 web
```

多 Agent 入口：`问题 → Planner（子问题 + 检索式）→ Retriever（多路检索、去重证据池）
→ Executor（带 [n] 草稿）→ Critic（pass / rework / refuse）`，最多 2 轮。

## 快速开始（PowerShell）

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt

# torch 别直接 pip install：PyPI 的 Windows 轮子是 CPU-only，装完不报错、只是慢十倍
pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128

python scripts\check_env.py    # 设备 / 维度 / 自洽 / 语义，四项全过再往下
```

模型权重落在 `models/hf`（gitignore），走 `HF_ENDPOINT=https://hf-mirror.com`，
这套设置在 `src/hf.py` 里统一管。

### 检索与问答

```powershell
python scripts\search.py                                   # 交互检索：:k 10 改条数，:tok 分词，:q 退出
python scripts\search.py "SESSION_COOKIE_DOMAIN 不生效" -k 3
python scripts\ask.py "DEBUG 改成 False 之后报 DisallowedHost 怎么回事"
python scripts\ask.py "..." --prompt                       # 顺便打印拼好的 prompt
python scripts\serve.py --port 8000                        # 网页问答
```

### 评测

```powershell
python scripts\eval.py --mode rrf_rerank                   # 检索层：Recall / MRR / 延迟
python scripts\eval_gen.py --limit 5                       # 生成层，先试 5 题
python scripts\eval_gen.py --only neg                      # 只跑 12 条负样本
python scripts\eval_gen.py --save tmp\gen.jsonl            # 存逐题明细，换口径可离线重算

python scripts\eval_agent.py --limit 6 --only neg          # 多 Agent 冒烟
python scripts\eval_agent.py --out-dir runs\agent_eval\120 # 120 题对照
python scripts\eval_agent.py --out-dir runs\agent_eval\120 --resume
python scripts\attribute_failures.py --run-dir runs\agent_eval\120 --out-dir runs\agent_eval\120
```

`eval_agent.py` 判分口径和 `eval_gen.py` 一致，多报过程指标（轮数、返工率、LLM 次数、
耗时中位、verdict、Planner fallback）。结果目录有 `results.jsonl`（可续跑）、`traces/<qid>.jsonl`、
`summary.json`、`summary.md`。只有 108 正 + 12 负全集才逐项和单 Agent 基线对照，子集标「不比较」。

`attribute_failures.py` 只读 `results.jsonl` + `traces/`，不调模型，按五类统计并给 qid：
检索未召回 / 重排挤落 / 切分打散 / 引用编造 / 拒答偏差，另给一份互斥主轴。

### 多 Agent

```powershell
python -m src.agent.planner "Django 的 SESSION_COOKIE_AGE 和 CSRF_COOKIE_AGE 默认值分别是多少？"
python scripts\ask_agent.py "DEBUG 改成 False 之后报 DisallowedHost 怎么回事"
python scripts\ask_agent.py "..." --max-rounds 2 --show-trace
python scripts\ask_agent.py "如何用 Rust 写一个 web 服务"    # 语料外，应拒答
```

| 角色 | 文件 | 做什么 |
| --- | --- | --- |
| Planner | `src/agent/planner.py` | 问题拆成子问题和 ≤4 条检索式；JSON 解析失败重试 1 次，再失败退回原问题 |
| Retriever | `src/agent/retriever.py` | 逐个检索、按 chunk_id 去重取最高分，上限 8 条 / 4000 token |
| Executor | `src/agent/executor.py` | 复用 `generate()` 出带 `[n]` 的草稿 |
| Critic | `src/agent/critic.py` | 规则层（非法引用、生成失败）一票 rework，优先于模型层 JSON 评审 |

编排在 `src/agent/orchestrator.py`，每步写进 `RunTrace`，CLI / 评测 / 归因共用同一份 JSONL 轨迹。
`ask_agent.py` 输出五段：计划、证据池、每轮草稿与裁决、终稿 + 引用、统计；轨迹落 `runs/agent/<时间戳>.jsonl`。
生成失败（如额度 403）时终稿标 `[生成失败]`、`verdict=exhausted`，退出码 1，不冒充拒答。

### MySQL 数据层

```powershell
python scripts\import_corpus.py              # 建表 + 导入，已导入的只写新文档
python scripts\import_corpus.py --verify     # 逐字段比对库与 corpus.jsonl
python scripts\export_corpus.py --verify
python scripts\check_incremental.py          # 增量自检，塞一篇假文档看是否只入库它
```

连接走 `.env` 的 `MYSQL_*`。MySQL 不进检索主路径，只存会话、消息、文档/chunk 元数据和问答日志；
连不上就关掉记录功能（`/health` 的 `db=false`），问答照常。
`chunk.vector_row` 是 DB 和向量表 npy 的行号对齐锚点。

## 配置

环境变量，或项目根 `.env`（不进 git，已有环境变量优先）：

| 变量 | 作用 |
| --- | --- |
| `LLM_API_KEY` / `LLM_BASE_URL` / `LLM_MODEL` | 生成、改写、Planner、Critic 共用的 LLM 配置，默认 `qwen4-max` |
| `LLM_ENABLE_THINKING` | 可选。设为 `false` 时给四处 LLM 请求加 `enable_thinking: false`（deepseek-v4.1-flash 这类思考模型用，省 token、防空正文）；默认不传，qwen4-max 行为不变 |
| `RERANK_API_KEY` / `RERANK_URL` / `RERANK_MODEL` | API 重排，目前留空，线上走本地 bge-reranker |
| `MYSQL_*` | MySQL 连接，见上 |
| `RAG_CORS_ORIGINS` | CORS 白名单，逗号分隔；默认只放行本机 `127.0.0.1:8000` / `localhost:8000` |
| `RAG_MAX_CONCURRENCY` | 同时跑几路检索+生成，默认 1；serve.py 也可用 `--max-concurrency` |

## HTTP 接口

`scripts/serve.py` 起服务后：

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| `GET` | `/ask?q=&n=&thinking=` | SSE 单轮，给 EventSource / curl |
| `POST` | `/ask` | SSE 多轮，body 带 `history` |
| `GET` | `/agent?q=&n=&max_rounds=` | SSE 多 Agent 单轮 |
| `POST` | `/agent` | SSE 多 Agent 多轮，`history` / `n` / `max_rounds`（1~4，默认 2） |
| `GET` | `/corpus` | 知识库画像，给左侧面板 |
| `GET` | `/health` | 探针，含启动耗时和 db 状态 |

`/ask` 事件顺序固定 `sources → thinking → delta → done`，出错走 `error`；
客户端收到 `done` 要主动断开，否则 EventSource 会自动重连、白跑一次生成。
`/agent` 不流式推正文，事件名就是角色名（`planner / retriever / executor / critic / final`），
每条 data 和 `runs/agent/` 的 JSONL 同构、多一个 `kind`，异常折成 `error(stage=agent)`。

```powershell
curl -N "http://127.0.0.1:8000/agent?q=DEBUG%20改成%20False%20后报%20DisallowedHost%20怎么回事"
```

## 目录

```text
data/raw/  data/urls/  data/manifest.jsonl   原始抓取与账本（raw 不入库）
data/corpus.jsonl                            切好的 chunk（可重建）
data/eval/qa.jsonl                           120 题评测集（入库）
src/ingest/      crawl / parse / formats / layout
src/retrieval/   bm25 / vector / vector_hnsw / fuse / rerank / rerank_api / rewrite
src/generate/    context（拼装）/ answer（评测口径）/ stream（线上流式）
src/agent/       schema / planner / retriever / executor / critic / orchestrator
src/db/          schema.sql / crud.py
src/hf.py        HF 镜像与缓存目录统一设置
web/index.html   单页前端，原生 JS，无构建链
scripts/         入口脚本：build / embed_corpus / search / ask / serve / eval* / import_corpus ...
models/          模型权重与 HF 缓存（不入库）
```

## 几个实现取舍

BM25 和向量都要。函数名、配置项、报错码这类查询，向量容易滑到近义概念，BM25 兜住字面这一路。
融合用 RRF 是因为它只看名次，不用管两路分数量纲。

切分顺着 `<section>` 递归，不按字数硬切，代码块不会被拦腰截断，每块带 `title_path`。
单块上限 600 字，同一小节仍会拆成几块，靠拼装层的同小节合并补回来。

检索默认暴力内积，16,869 × 768 几毫秒、结果精确。另有一个自研 HNSW 后端
（`src/retrieval/vector_hnsw.py`，内核在独立仓库 `hnsw-ivfpq-vector-search`），
用 `--mode vector_hnsw` / `rrf_hnsw` 启用，实测召回代价 < 1.5%。

MySQL 不进检索。倒排是 pickle，向量是 (16869, 768) 的 float32 npy，塞进 MySQL 只能当 BLOB
取出来再算，慢一个数量级，所以库里只放业务数据。

服务启动把模型建一次（lifespan），并发用信号量串行化，避免两个请求抢同一块显存；
CORS 默认只放本机，要对外部署用 `RAG_CORS_ORIGINS` 指定域。

## 多 Agent 进度

| 步骤 | 内容 | 状态 |
| --- | --- | --- |
| step12 | 数据契约 + Planner | 完成 |
| step13 | Retriever 多查询 + 证据池 | 完成 |
| step14 | Executor + Critic + 返工闭环 + JSONL 轨迹 | 完成 |
| step15 | CLI `ask_agent.py` | 完成 |
| step16 | 120 题对照评测 | 完成（同模型 -11.1 pp，见 experiments.md） |
| step17 | 五类失败归因 `attribute_failures.py` | 完成 |
| step18 | `serve.py` `/agent` SSE + `Orchestrator.run(on_event=...)` | 完成 |

改之前注意三条：不动 `eval.py` / `eval_gen.py` 的基线口径；改 `context.py` 前跑
`tmp/prompt_snapshot.py` 确认 5 条 prompt 的 sha256 没变；引用校验和拒答判定在
`answer.py` 与 `stream.py` 两边要同步改。

## 已知问题

- `symptom` 类引用命中偏低：chunk 级 0.481、节级 0.704，同一小节的答案被切散了。
- q011 / q023 / q052 会编造不存在的编号，换模型仍在，prompt 约束还不够硬。
- 温度 0.25 下同题重跑会翻结论（12 条里翻过 3 条），拒答率这类比例要多轮取均值。
- 多 Agent 目前不如单 Agent（见上），主因 Critic 过度返工，61/120 题走到 `exhausted`。
