"""多 Agent 协作层：Planner / Retriever / Executor / Critic + 编排（step12 起）。

模块分工（与 PLAN_PERSONAL_AGENT.md 对齐）：
    schema.py     数据契约：Plan / Evidence / Critique / RunTrace
    planner.py    问题 -> 子问题 + 检索式（step12）
    retriever.py  多路检索 -> 去重证据池（step13）
    executor.py   证据池 -> 带 [n] 引用的草稿（step14）
    critic.py     规则 + LLM 评审 -> pass / rework / refuse（step14）
    orchestrator.py  编排循环 + 返工 + 轨迹（step14）
"""
