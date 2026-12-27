# PLAN · Personal Agent 多 Agent 升级（step12–17）

> 2026-12-27 制定。目标：把现有 RAG 问答系统升级为简历里的
> **「Personal Agent：个人长期记忆的多 agent 文档学习助理」**，
> 补齐简历已写、代码还没有的「多 Agent 协作」与「失败归因迭代」。
> 规划给下一段对话用：从 step12 开始，一步一个验收，代码由用户自己写。

## 0. 当前状态（2026-12-27 核实）

- 仓库：`E:\workcode\rag-hybrid-retrieval-qa`，最新 commit `2b2df9e`（HNSW 后端），工作区干净。
- 已完成：step1–11 —— 语料 584 篇 / 16,869 chunk、BM25 + bge-base + RRF + bge-reranker、
  120 题评测集（108 正 + 12 负）、`answer.py`（评测口径）/ `stream.py`（线上）、
  FastAPI + SSE + web 单页、MySQL 五表、content_hash/text_hash 增量；另有可选 HNSW 后端。
- 现有基线（2026-12-04，qwen4-max，rrf_rerank）：
  - 检索 Recall@5 **0.7278** / 节级 0.7819，MRR 0.5696
  - 引用命中 chunk **0.6759**（73/108）/ 节级 0.7778；引用合法率 **0.9630**（104/108）
  - 负样本拒答 **12/12**；正样本真误拒 **0**
  - 120 题是唯一口径；60 题及更早数字作废。
- 简历已写但代码/记录**还没有**的四处：
  1. **多 Agent 协作**（Planner / Retriever / Executor / Critic 四角色、证据不足拒答并返工）——代码里没有（全仓 grep 无）。
  2. **五类失败归因并调参回归**——只有零散未命中归因，没有正式五类统计脚本/记录。
  3. **引用合法率 0.8650 → 0.9630**——全仓（含 tmp/experiments.md）搜不到 `0.8650`，起点数无据。
  4. 简历写「HTML、Markdown 格式」——实际还支持 reStructuredText（且 HNSW 已做，可补一句）。

## 1. 目标与边界

- **要做**：`src/agent/` 四角色 + 编排循环 + 返工；CLI 入口；120 题对照评测；五类归因；记录与文档。
- **不做**：不引 LangChain/LangGraph 等框架（保持自研风格）；不重切语料、不换检索模型；
  不给每个角色配不同模型（同 qwen4-max + 不同 prompt）；不动现有 `scripts/eval.py` /
  `eval_gen.py` 的基线口径（多 Agent 结果另开报告，与基线并列呈现）。
- **复用优先**：
  - 检索器：`scripts/eval.py::build_retriever(args, rows, CORPUS)`（和 `scripts/ask.py` 一样的组装方式）
  - 上下文拼装：`src/generate/context.py` 的 `ChunkStore` / `ContextBuilder.build(q, hits, history=...)`
  - 生成与引用校验：`src/generate/answer.py` 的 `generate(asm)`、`parse_citations()`、`REFUSAL_MARK`
  - 评测判分口径：照 `scripts/eval_gen.py` 的统计方式（chunk 级 / 节级引用命中、合法率、正/负样本拒答）
  - 红线：改 `context.py` 先跑 `tmp/prompt_snapshot.py` 验 5 条 sha256 不变；
    改引用/拒答判定必须 `answer.py` 与 `stream.py` 两边同步。

## 2. 设计（四角色放在 `src/agent/`）

```
src/agent/
  __init__.py
  schema.py        # Plan / Evidence / Draft / Critique / RunTrace 数据类
  planner.py       # Planner：问题 -> Plan（子问题 + 检索式列表，JSON）
  retriever.py     # Retriever：Plan.queries -> 多路检索 -> 去重证据池
  executor.py      # Executor：证据池 + 原问题 -> 答案（复用 generate）
  critic.py        # Critic：规则 + LLM 双检 -> verdict / 返工方向
  orchestrator.py  # 编排：Planner → (Retriever → Executor → Critic)×N → 终稿/拒答
scripts/
  ask_agent.py     # 单条 CLI：打印 计划 → 证据 → 草稿 → 评审 → 终稿 + 轨迹
  eval_agent.py    # 120 题对照评测（多 Agent vs 单 Agent 基线）
  attribute_failures.py  # 五类失败归因统计
runs/agent/        # 轨迹 JSONL（不入库）
```

流程（默认上界：`max_rounds=2`）：

1. **Planner**（1 次 LLM 调用）：输入原问题（可带 history），输出 JSON
   `{"sub_questions": [...], "queries": [...]}`；queries 1–4 条；解析失败重试 1 次，
   仍失败则 `queries=[原问题]` 兜底。
2. **Retriever**（无 LLM）：对每条 query 调 `retriever.search(q, k)`，按 chunk_id 去重，
   保留 (best_score, from_query, rank)，截断为证据池（≤8 条 / 预算 token 内）；
   之后走现有 `ContextBuilder.build`（内含同小节合并、引用编号 1..n 重排）。
3. **Executor**（1 次 LLM 调用）：复用 `generate(asm)` 的 prompt 与拒答口径，
   产出带 `[n]` 的答案。
4. **Critic**（规则 + 1 次 LLM 调用）：
   - 规则层：`parse_citations` 出现非法编号 → 必 `rework`；
   - LLM 层输出 JSON `{"verdict": "pass|rework|refuse", "issues": [...], "new_queries": [...]}`：
     判「证据是否覆盖子问题 / 引用是否合法 / 是否应拒答」；
   - `rework` 且给了 `new_queries` → 回 Retriever 补查；否则带回 issues 重走 Executor；
   - `refuse` → 用 `REFUSAL_MARK` 拒答；轮数用完仍不过 → 保守收尾（拒答或带 alert 的终稿）。
5. 全程写 JSONL 轨迹：每步角色、耗时、verdict、queries、证据 chunk_id 列表、LLM 调用次数。

## 3. 六步计划（step12–17，建议每步一天内，先写测试/冒烟再继续）

### step12 · 数据契约 + Planner（不动现有链路）
- 做什么：`src/agent/schema.py`（Plan/Evidence/Critique/RunTrace）与 `planner.py`；
  prompt 要求严格 JSON（sub_questions + queries ≤4），解析失败重试 1 次、再失败兜底。
- 验收：3 个不同问题（多跳 / 单跳 / 语料外）能打印出合法 Plan；坏 JSON 用例会触发 fallback；
  单独 `python -m src.agent.planner "..."`（或小脚本）可跑。

### step13 · Retriever：多查询检索 + 证据池
- 做什么：`retriever.py`；输入 Plan.queries，逐个 `retriever.search(q, k)`（多跳题可取两次），
  按 chunk_id 去重合并、记 best score 与来源 query、设置上限与预算截断；输出 hits 供
  `ContextBuilder.build` 使用。
- 验收：拿一条多跳 gold 题（如「CHUNK 切分 / 跨两个文档」类型，可用评测集里的题），
  证据池同时命中两个 gold chunk；重复 query 不重复计；不调 LLM 就能跑。

### step14 · Executor + Critic + 返工闭环
- 做什么：`executor.py`（封装 generate + 反馈提示）、`critic.py`（规则 + LLM）、`orchestrator.py`
  （loop：retriever → executor → critic，`max_rounds=2`，返工/拒答/超轮路径、JSONL 轨迹）。
- 验收：
  - 多跳题：Critic 判 pass，终稿带合法 `[n]`；
  - 语料外题（负样本）：Critic 判 refuse，终稿走 `REFUSAL_MARK`；
  - 人为让草稿带非法 `[9]`（stub）→ Critic 判 rework 并进入第 2 轮；
  - 轨迹 JSONL 可打印完整路径（planner → retrieve → draft → critique → final）。

### step15 · CLI 入口 `scripts/ask_agent.py`（线上接入可选）
- 做什么：单条命令跑全流程，打印「计划 / 证据数 / 草稿 → 评审 verdict / 终稿 + 引用」，
  落轨迹 `runs/agent/<ts>.jsonl`；`--max-rounds`、`--show-trace` 参数。
  （`serve.py` 加 `mode=agent` 可做可不做；不阻塞简历——做了更好演示。）
- 验收：3 类题（多跳 / 单跳 / 语料外）都能一条命令跑完；不破坏 `scripts/ask.py` 与 `serve.py`。

### step16 · 120 题对照评测（关键产出）
- 做什么：`scripts/eval_agent.py`：
  - 读 `data/eval/qa.jsonl`（120 题：108 正 + 12 负）；
  - 走多 Agent 管线，判分口径与 `eval_gen.py` 一致：chunk 级/节级引用命中、引用合法率、
    负样本拒答、正样本真误拒；加过程指标：平均轮数、返工率、LLM 调用次数、平均耗时（token 若可取）；
  - 结果按题落盘支持续跑（`--resume`）、先 `--limit 20` 冒烟再全量。
- 验收：产出一张「多 Agent vs 单 Agent 基线」对比表；数字写进 `experiments.md`。
  **这张表同时回答两个简历问题**：
  - 多 Agent 相对基线涨跌（引用命中、合法率、拒答、成本）；
  - 「引用合法率 0.8650→0.9630」是否成立：若测出来是另一个起点，要么用真实验前后值，
    要么删掉「0.8650」改成基线 0.9630——不许没数据就写。

### step17 · 五类失败归因 + 记录与文档
- 做什么：`scripts/attribute_failures.py`，按五类统计并给 qid 例子：
  1. 检索未召回（gold 不在候选池）
  2. 重排挤落（在池内但没进最终证据）
  3. 切分打散（节级命中、chunk 级未中）
  4. 引用编造（出现非法 `[n]`）
  5. 拒答偏差（该答却拒 / 不该答硬答）
  输出表 + 例子 → 写进 `experiments.md`；更新 README（多 Agent 架构 + 命令）、PROGRESS.md。
- 验收：能打印五类计数与各自 qid 列表；README 有「多 Agent 协作」一节；
  既有 `eval.py` / `eval_gen.py` 基线重跑不变（或说明为何变）。

## 4. 评测口径（不变 + 新增）

- 不变：120 题（108 正 + 12 负）；chunk 级/节级双口径；`REFUSAL_MARK`「文档中未涉及」+ 前 60 字判拒答；
  `ret_ok`（检索候选是否含 gold）用于区分「真误拒」与「检索没找到」。
- 新增过程指标：平均对话轮数、Critic 返工次数/返工率、LLM 调用次数、端到端耗时、崩溃/超时数。
- 公平对照：多 Agent 与单 Agent 用同一 retrieval 模式（rrf_rerank）、同一模型（qwen4-max）、
  同一 temperature；基线数字沿用 12-04 的 0.6759/0.7778/0.9630/12-12-0。

## 5. 风险与红线

- 多 Agent 每題 ~3–5 次 LLM 调用：120 题耗时 40–80 分钟 → 先 `--limit`、按 qid 缓存/续跑。
- Critic 可能「总判 rework」→ 规则优先（非法引用一票 rework），LLM 只给理由与补查 query；
  `max_rounds` 硬上限 2，绝不无限循环。
- 不夸大结果：如果多 Agent 没有提升（或更差/更贵），照实写进报告和简历（改措辞，不改数据）。
- 不改基线引擎：多 Agent 是新增入口，单 Agent（eval_gen）仍是「原口径」；两者分开报数。
- 不确定零宽字符坑（粘贴代码会出现 `&#8203;`）——写完先直接跑一次验证。

## 6. 简历对应清单（做完 step16–17 再填）

| 简历里的话 | 状态 / 需要的证据 |
|---|---|
| 知识库 584 篇 / 1.6 万 chunk、两级增量、标题树 | ✅ 已有 |
| BM25 + bge-base + RRF + bge-reranker、Recall@5 0.7278 | ✅ 已有（HNSW 可选，可补一句） |
| 长期记忆（token 预算 / 指代拼接 / MySQL 五表 / 会话恢复） | ✅ 已有 |
| 工程（FastAPI + SSE + Web + 引用点击溯源） | ✅ 已有 |
| **Planner / Retriever / Executor / Critic 四角色、拒答返工** | ⏳ step12–15 实现；step16 出对照数 |
| **五类失败归因并调参回归** | ⏳ step17；五类名字要和代码一致 |
| **引用合法率 0.8650 → 0.9630** | ❗查无实据：改成真实基线 0.9630 或 step16 实测前后值 |
| 描述里的「HTML、Markdown 格式」 | 改为「HTML / reStructuredText / Markdown」 |
