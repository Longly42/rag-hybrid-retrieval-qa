"""Orchestrator：把 Planner → Retriever → Executor → Critic 串成一个闭环。

流程（默认 max_rounds=2，硬上限，绝不无限循环）：
    1. Planner        问题 -> Plan（子问题 + 检索式，失败兜底 queries=[原问题]）
    2. Retriever      Plan.queries -> 去重证据池
    3. 循环 round=1..max_rounds：
         Executor     证据池 + 原问题（+ 上轮评审意见）-> 带 [n] 的草稿
         Critic       规则层 + 模型层 -> pass / rework / refuse
         - pass     -> 终稿 = 草稿，结束
         - refuse   -> 终稿 = REFUSAL_MARK，结束
         - rework   -> 给了 new_queries 就先回 Retriever 补查进证据池；
                       带着 issues 进入下一轮 Executor
    4. 轮数用完仍 rework -> 保守收尾（exhausted）：
         - 生成失败（网络/额度）-> 空答案 + error，不冒充拒答
         - 终稿仍有编造引用   -> 拒答，宁可说没有也不交带病答案
         - 模型自报拒答       -> 保留它的拒答原文
         - 其余               -> 交草稿，但把遗留 issues 放进 alert

为什么 refuse 的终稿一律用固定的 REFUSAL_MARK：
    评测口径按「开头 60 字内出现 REFUSAL_MARK」判拒答（见 answer.py）。
    评审判 refuse 时草稿可能是硬答的一段话，直接交出去就成了误答；
    统一换成 REFUSAL_MARK，口径和单 Agent 完全对齐，也不会把评审的理由
    混进答案正文里（issues 留在轨迹里可查）。

为什么生成失败不判 refuse：
    「模型没调通」和「文档里没有」是两回事。前者 error 有值、answer 为空，
    统计时计入失败而不是拒答；混在一起会把系统故障算成「模型学会了拒答」。

为什么每条事件都写进 RunTrace：
    多 Agent 每一步都是一次决策（拆了什么题、召回了什么、评审说了什么），
    只留最终答案的话，涨了跌了都归因不到具体角色。轨迹按 seq 顺序落 JSONL，
    线上排查和 120 题对照评测共用同一份记录。

用法（step15 的 scripts/ask_agent.py 会包一层 CLI；这里只暴露类）：
    orch = Orchestrator(agent_retriever, builder)
    result = orch.run("问题", trace_path="runs/agent/demo.jsonl")
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable

from ..generate.answer import REFUSAL_MARK
from ..generate.context import ContextBuilder
from .critic import Critic
from .executor import Executor
from .planner import make_plan
from .retriever import AgentRetriever, EvidencePool
from .schema import (
    VERDICT_PASS,
    VERDICT_REFUSE,
    VERDICT_REWORK,
    Critique,
    Plan,
    RunTrace,
)

DEFAULT_MAX_ROUNDS = 2


@dataclass
class AgentResult:
    """一次多 Agent 运行的结果。trace 里是全过程，这里只放终稿和统计。"""

    question: str
    answer: str
    citations: list[str]                 # 终稿引用的 chunk_id（拒答时为空）
    refused: bool
    verdict: str                         # pass / refuse / exhausted
    rounds: int                          # 实际执行 Executor 的轮数
    plan: Plan
    pool: EvidencePool
    trace: RunTrace
    llm_calls: int
    latency_ms: float
    error: str | None = None             # 生成失败（网络/额度）时才有值
    alert: list[str] = field(default_factory=list)  # 超轮未过时遗留的评审问题

    def to_dict(self) -> dict[str, Any]:
        return {
            "question": self.question,
            "answer": self.answer,
            "citations": list(self.citations),
            "refused": self.refused,
            "verdict": self.verdict,
            "rounds": self.rounds,
            "llm_calls": self.llm_calls,
            "latency_ms": round(self.latency_ms, 1),
            "error": self.error,
            "alert": list(self.alert),
            "plan": self.plan.to_dict(),
            "trace": list(self.trace.events),
        }


class Orchestrator:
    def __init__(
        self,
        retriever: AgentRetriever,
        builder: ContextBuilder,
        *,
        executor: Executor | None = None,
        critic: Critic | None = None,
        max_rounds: int = DEFAULT_MAX_ROUNDS,
        planner_call: Callable[[str], str] | None = None,
        critic_call: Callable[[str], str] | None = None,
    ):
        if max_rounds < 1:
            raise ValueError("max_rounds 至少为 1")
        self.retriever = retriever
        self.builder = builder
        self.executor = executor or Executor(builder)
        self.critic = critic or Critic(store=builder.store)
        if critic_call is not None:
            self.critic.call = critic_call      # 离线验收 / 单测注入假评审模型
        self.max_rounds = max_rounds
        self.planner_call = planner_call        # 同上：注入假规划模型

    @staticmethod
    def _feedback_text(critique: Critique, added_queries: list[str] | None = None) -> str:
        lines = [f"- {x}" for x in critique.issues] or [
            "- 上一轮未通过评审，请重新检查证据覆盖与引用是否准确。"
        ]
        if added_queries:
            lines.append(f"（已根据评审建议补充检索：{'；'.join(added_queries)}）")
        return "\n".join(lines)

    def run(
        self,
        question: str,
        *,
        history: list[dict] | None = None,
        trace_path: str | None = None,
        on_event: Callable[[dict[str, Any]], None] | None = None,
    ) -> AgentResult:
        """跑完整闭环。on_event 是可选的实时观察者（如 serve.py 的 SSE 推送）：
        每条事件进 trace 后立刻回调一次；回调抛异常只吞掉，不能把问答链路带崩。"""
        q = (question or "").strip()
        if not q:
            raise ValueError("question 不能为空")
        t_start = time.perf_counter()
        trace = RunTrace(question=q)
        llm_calls = 0

        def emit(ev: dict[str, Any]) -> None:
            if on_event is None:
                return
            try:
                on_event(ev)
            except Exception:
                pass

        def add(role: str, **fields: Any) -> dict[str, Any]:
            """写轨迹并同步推给观察者（SSE 端按 role 转成同名事件）。"""
            ev = trace.add(role, **fields)
            emit(ev)
            return ev

        # 1) Planner
        t0 = time.perf_counter()
        plan = make_plan(q, history, call=self.planner_call)
        ms = (time.perf_counter() - t0) * 1000
        llm_calls += plan.attempts
        add(
            "planner",
            sub_questions=list(plan.sub_questions),
            queries=list(plan.queries),
            fallback=plan.fallback,
            attempts=plan.attempts,
            error=plan.error,
            ms=round(ms, 1),
            llm_calls=plan.attempts,
        )

        # 2) Retriever（第一轮：Plan.queries 全量）
        t0 = time.perf_counter()
        pool = self.retriever.retrieve(plan.queries)
        ms = (time.perf_counter() - t0) * 1000
        add(
            "retriever",
            round=0,
            queries=list(pool.queries),
            skipped=list(pool.skipped),
            evidence=[e.to_dict() for e in pool.evidences],
            tokens=pool.tokens,
            dropped_cap=pool.dropped_cap,
            dropped_budget=pool.dropped_budget,
            ms=round(ms, 1),
            llm_calls=0,
        )

        # 3) Retriever -> Executor -> Critic 返工闭环
        feedback: str | None = None
        draft = None
        critique: Critique | None = None
        verdict = ""
        rounds = 0
        for rnd in range(1, self.max_rounds + 1):
            rounds = rnd

            t0 = time.perf_counter()
            ex = self.executor.run(q, pool.hits(), history=history, feedback=feedback)
            ms = (time.perf_counter() - t0) * 1000
            asm, draft = ex.assembled, ex.answer
            exec_calls = 1 if asm.sources else 0   # 无材料时 generate 直接拒答，不调模型
            llm_calls += exec_calls
            add(
                "executor",
                round=rnd,
                feedback=feedback,
                sources=[
                    {"idx": s.idx, "chunk_id": s.chunk_id, "title_path": s.title_path}
                    for s in asm.sources
                ],
                citations=list(draft.citations),
                invalid=list(draft.invalid),
                refused=bool(draft.refused),
                error=draft.error,
                tokens=asm.tokens_total,
                ms=round(ms, 1),
                llm_calls=exec_calls,
            )

            t0 = time.perf_counter()
            critique = self.critic.review(
                q, draft, asm, plan=plan, round=rnd, searched=pool.queries
            )
            ms = (time.perf_counter() - t0) * 1000
            llm_calls += self.critic.last_attempts
            add(
                "critic",
                round=rnd,
                verdict=critique.verdict,
                issues=list(critique.issues),
                new_queries=list(critique.new_queries),
                source=critique.source,
                ms=round(ms, 1),
                llm_calls=self.critic.last_attempts,
            )

            if critique.verdict != VERDICT_REWORK:
                verdict = critique.verdict
                break
            if rnd == self.max_rounds:
                verdict = "exhausted"
                break

            added: list[str] = []
            if critique.new_queries:
                prev_queries = set(pool.queries)
                t0 = time.perf_counter()
                pool = self.retriever.retrieve(critique.new_queries, pool=pool)
                ms = (time.perf_counter() - t0) * 1000
                added = [x for x in pool.queries if x not in prev_queries]
                add(
                    "retriever",
                    round=rnd,
                    queries=added,
                    skipped=list(pool.skipped),
                    evidence=[e.to_dict() for e in pool.evidences],
                    tokens=pool.tokens,
                    dropped_cap=pool.dropped_cap,
                    dropped_budget=pool.dropped_budget,
                    ms=round(ms, 1),
                    llm_calls=0,
                )
            feedback = self._feedback_text(critique, added)

        assert draft is not None and critique is not None  # max_rounds>=1 保证跑过一轮

        # 4) 终稿
        error: str | None = None
        alert: list[str] = []
        if verdict == VERDICT_PASS:
            final_text = draft.text
            refused = bool(draft.refused)
            citations = [] if refused else list(draft.chunk_ids)
            error = None if refused else draft.error
        elif verdict == VERDICT_REFUSE:
            final_text, refused, citations = REFUSAL_MARK, True, []
        else:  # exhausted
            alert = list(critique.issues)
            if draft.error and not draft.refused:
                final_text, refused, citations, error = "", False, [], draft.error
            elif draft.invalid:
                # 带病终稿（编造编号）不交出去：保守拒答，问题和原因留在 alert
                final_text, refused, citations = REFUSAL_MARK, True, []
            elif draft.refused:
                final_text, refused, citations = (draft.text or REFUSAL_MARK), True, []
            else:
                final_text, refused, citations = draft.text, False, list(draft.chunk_ids)

        latency_ms = (time.perf_counter() - t_start) * 1000
        add(
            "final",
            verdict=verdict,
            refused=refused,
            citations=list(citations),
            rounds=rounds,
            llm_calls=llm_calls,
            alert=list(alert),
            error=error,
            answer=final_text[:300],
            ms=round(latency_ms, 1),
        )

        result = AgentResult(
            question=q,
            answer=final_text,
            citations=citations,
            refused=refused,
            verdict=verdict,
            rounds=rounds,
            plan=plan,
            pool=pool,
            trace=trace,
            llm_calls=llm_calls,
            latency_ms=latency_ms,
            error=error,
            alert=alert,
        )
        if trace_path:
            trace.write_jsonl(trace_path)
        return result
