"""多 Agent 问答 CLI：问题 → Planner → Retriever → Executor → Critic → 终稿（step15）。

为什么在 Orchestrator 之上还要包一层脚本：
    step12–14 交付的是库（src/agent/*），验收靠的是临时脚本注入假模型。
    真实链路的毛病（Planner 输出坏 JSON、Critic 总判 rework、返工两轮还是编引用、
    额度用完 403）只有在终端里对着一道真题跑一遍才看得见。这个脚本就是
    「人工验收器」：把每一步的角色动作按人读得懂的顺序打出来，并把完整事件
    落成 JSONL，线上排查与 120 题对照评测共用同一份轨迹格式。

为什么不复用 scripts/ask.py：
    ask.py 是单 Agent 基线（一次检索 → 一次生成），指标口径绑定 eval_gen.py；
    多 Agent 是新增入口、另开报告，两者并列呈现而不是替换关系（见 PLAN 第 5 节）。

输出分五段：
    计划       Planner 拆出的子问题 + 检索式（fallback 时注明原因）
    证据池     Retriever 检索了几条 query、入池多少块、token 占用、去重跳过
    过程       每轮 Executor 草稿（引用 / 非法 / 拒答）+ Critic 裁决与返工方向
    终稿       答案正文 + 引用来源（标题 + URL）；拒答 / 生成失败分别标出
    统计       verdict / 轮数 / LLM 调用次数 / 耗时 / 轨迹路径

用法（项目根目录，venv 解释器）：
    python scripts/ask_agent.py "DEBUG=False 后报 DisallowedHost 怎么回事"
    python scripts/ask_agent.py "..." --max-rounds 2 --show-trace
    python scripts/ask_agent.py "如何用 Rust 写一个 web 服务"     # 语料外，应拒答
    python scripts/ask_agent.py "..." --no-trace                  # 只看输出不落盘
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.eval import build_retriever  # noqa: E402，检索器组装只此一处
from scripts.search import load_corpus  # noqa: E402
from src.agent.orchestrator import AgentResult, Orchestrator  # noqa: E402
from src.agent.retriever import AgentRetriever  # noqa: E402
from src.generate.context import ChunkStore, ContextBuilder  # noqa: E402

CORPUS = ROOT / "data" / "corpus.jsonl"
TRACE_DIR = ROOT / "runs" / "agent"
BAR = "─" * 72

MODES = ("bm25", "vector", "rrf", "rrf_rerank", "rrf_rerank_api")


@dataclass
class AgentStack:
    """一条组装好的多 Agent 链路 + 渲染要用的元数据。

    rows 是语料原始行（节级口径的 sec_of 要用），store 用来把引用 chunk_id
    翻成标题和 URL。两者都只读，可被 eval_agent.py 复用。
    """

    orchestrator: Orchestrator
    store: ChunkStore
    rows: list[dict]


def build_stack(
    *,
    mode: str = "rrf_rerank",
    k: int = 5,
    n: int = 5,
    budget: int = 6000,
    max_rounds: int = 2,
    rewrite: int = 0,
) -> AgentStack:
    """组装多 Agent 链路：检索器和 scripts/ask.py 同一套，ContextBuilder 用同一套。

    只做一次向量模型预热（和 eval.py / ask.py 一致），避免首次加载的 ~10s
    记到第一条检索式头上。
    """
    ns = SimpleNamespace(mode=mode, k1=1.5, b=0.75, depth=50, rrf_k=60,
                         rebuild=False, rewrite=rewrite, no_title=False)
    rows = load_corpus(CORPUS)
    retriever = build_retriever(ns, rows, CORPUS)
    store = ChunkStore(CORPUS)
    builder = ContextBuilder(store, n=n, budget=budget)
    agent_retriever = AgentRetriever(retriever, k=k, store=store)
    retriever.search("预热", 1)
    orch = Orchestrator(agent_retriever, builder, max_rounds=max_rounds)
    return AgentStack(orchestrator=orch, store=store, rows=rows)


# ---------------- 渲染 ----------------
def _brief(text: str, limit: int = 120) -> str:
    one = " ".join((text or "").split())
    return one if len(one) <= limit else one[:limit] + "…"


def _render_plan(plan) -> None:
    print("\n── 计划 " + "─" * 65)
    if plan.sub_questions:
        for i, sq in enumerate(plan.sub_questions, 1):
            print(f"  子问题 {i}：{sq}")
    else:
        print("  子问题：（无）")
    for i, q in enumerate(plan.queries, 1):
        print(f"  检索式 {i}：{q}")
    if plan.fallback:
        print(f"  [fallback] Planner 输出非法，退化为原问题检索：{_brief(plan.error or '', 100)}")


def _render_pool(ev: dict) -> None:
    print("\n── 证据池 " + "─" * 64)
    evidence = ev.get("evidence") or []
    print(f"  检索式 {len(ev.get('queries') or [])} 条 → 入池 {len(evidence)} 块 · "
          f"{ev.get('tokens', 0)} token · 上限截掉 {ev.get('dropped_cap', 0)} · "
          f"预算截掉 {ev.get('dropped_budget', 0)}")
    if ev.get("skipped"):
        print(f"  重复检索式跳过：{ev['skipped']}")
    if evidence:
        top = evidence[:3]
        print("  最高分：" + " · ".join(f"{e['chunk_id']}({e['score']:.3f})" for e in top))
        print("  来源：" + " · ".join(f"{e['chunk_id'][-28:]}←「{_brief(e['from_query'], 24)}」#{e['rank']}"
                                        for e in top))


def _render_process(events: list[dict]) -> None:
    print("\n── 过程 " + "─" * 66)
    for ev in events:
        role = ev.get("role")
        if role == "executor":
            rnd = ev.get("round")
            flag = "拒答" if ev.get("refused") else "未拒答"
            if ev.get("error"):
                flag += f" / 失败：{_brief(str(ev['error']), 60)}"
            print(f"  第 {rnd} 轮 Executor：材料 {len(ev.get('sources') or [])} 条 · "
                  f"引用 {len(ev.get('citations') or [])} · 非法 {ev.get('invalid') or []} · {flag}")
            if ev.get("feedback"):
                print(f"    带上一轮评审意见：{_brief(str(ev['feedback']), 80)}")
        elif role == "critic":
            print(f"  第 {ev.get('round')} 轮 Critic：{ev.get('verdict')}（source={ev.get('source')}）"
                  f" · LLM {ev.get('llm_calls', 0)} 次")
            for issue in ev.get("issues") or []:
                print(f"    问题：{_brief(issue, 100)}")
            for nq in ev.get("new_queries") or []:
                print(f"    补查：{nq}")
        elif role == "retriever" and ev.get("round"):
            print(f"  第 {ev.get('round')} 轮补查：{ev.get('queries')} → 入池 {len(ev.get('evidence') or [])} 块")


def _render_final(result: AgentResult, store: ChunkStore, *, trace_path: Path | None,
                  show_trace: bool) -> None:
    print("\n── 终稿 " + "─" * 66)
    if result.error:
        print(f"[生成失败] {result.error}")
    elif result.refused:
        print(f"[拒答] {result.answer}")
    else:
        print(result.answer)

    if result.citations:
        print("\n── 引用 " + "─" * 66)
        for i, cid in enumerate(result.citations, 1):
            meta = store.get(cid)
            if meta is None:
                print(f"[{i}] {cid}（语料里找不到）")
                continue
            print(f"[{i}] {meta.title_path or '(无标题)'}")
            print(f"    {meta.url}")

    if result.alert:
        print("\n[!] 轮数用完仍有评审问题：" + "；".join(result.alert))

    print("\n── 统计 " + "─" * 66)
    print(f"verdict={result.verdict} · 轮数 {result.rounds} · LLM 调用 {result.llm_calls} 次 · "
          f"耗时 {result.latency_ms:.0f}ms")
    if trace_path is not None:
        print(f"轨迹 {trace_path}")
    if show_trace:
        print("\n── 轨迹（原始事件）" + "─" * 56)
        for ev in result.trace.events:
            print(json.dumps(ev, ensure_ascii=False, default=str))


def default_trace_path(trace_dir: Path | None = None, now: datetime | None = None) -> Path:
    """按时间戳生成轨迹路径；同一秒重复调用时加 -2/-3 后缀，不覆盖旧轨迹。"""
    base = (trace_dir or TRACE_DIR) / (now or datetime.now()).strftime("%Y%m%d-%H%M%S")
    path = base.with_name(base.name + ".jsonl")
    n = 2
    while path.exists():
        path = base.with_name(f"{base.name}-{n}.jsonl")
        n += 1
    return path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="多 Agent 问答：Planner → Retriever → Executor → Critic")
    ap.add_argument("query", help="用户问题")
    ap.add_argument("--mode", default="rrf_rerank", choices=MODES,
                    help="检索模式，默认 rrf_rerank（与单 Agent 基线一致）")
    ap.add_argument("-k", type=int, default=5, help="每条检索式取前 k 条（证据池上限 8）")
    ap.add_argument("--n", type=int, default=5, help="拼装最多放几条")
    ap.add_argument("--budget", type=int, default=6000, help="prompt token 预算")
    ap.add_argument("--max-rounds", type=int, default=2, help="Executor/Critic 最多几轮（硬上限，默认 2）")
    ap.add_argument("--rewrite", type=int, default=0, help="单 Agent 侧的查询改写变体数，默认关")
    ap.add_argument("--trace-dir", default=str(TRACE_DIR), help="轨迹 JSONL 输出目录")
    ap.add_argument("--no-trace", action="store_true", help="不落轨迹文件")
    ap.add_argument("--show-trace", action="store_true", help="同时打印原始轨迹事件")
    args = ap.parse_args(argv)

    if args.max_rounds < 1:
        ap.error("--max-rounds 至少为 1")

    t0 = time.perf_counter()
    stack = build_stack(mode=args.mode, k=args.k, n=args.n, budget=args.budget,
                        max_rounds=args.max_rounds, rewrite=args.rewrite)
    trace_path: Path | None = None
    if not args.no_trace:
        trace_path = default_trace_path(Path(args.trace_dir))
    trace_path_str = str(trace_path) if trace_path else None

    result = stack.orchestrator.run(args.query, trace_path=trace_path_str)

    events = result.trace.events
    first_pool = next((e for e in events if e.get("role") == "retriever" and e.get("round") == 0), None)

    print(f"\n问题：{args.query}")
    print(BAR)
    _render_plan(result.plan)
    if first_pool is not None:
        _render_pool(first_pool)
    _render_process(events)
    _render_final(result, stack.store, trace_path=trace_path, show_trace=args.show_trace)

    print(f"\n总耗时 {time.perf_counter() - t0:.1f}s（含加载检索模型）")
    return 1 if result.error else 0


if __name__ == "__main__":
    raise SystemExit(main())
