"""Retriever：把 Plan.queries 变成一份去重后的证据池——多 Agent 的第二步。

为什么不让 Executor 直接拿多条 query 的检索结果：
    同一个 chunk 很可能被两条检索式同时召回（尤其是原问题和它的改写）。
    不去重的话，它会在证据里占两个位置、拿两个引用编号，既浪费预算，又让
    「引用命中率」这类按 chunk 判的指标算重复。所以中间要有一层归并：
    一个 chunk 只留一条，分数取它在所有检索式里的最高分，并记下这个最高分
    是哪条检索式、排第几 —— 归因时能分清「原问题召回的」还是「补查捞到的」。

为什么保留的是「最高分」而不是累加：
    不同检索式的分数来自同一个重排器，量纲一致但不代表能相加。累加会让
    「被两条查询各排第 5」的块压过「被一条查询排第 1」的块，后者才是真的强相关。
    取 max 是最保守也最好解释的合并方式：分高就是分高，来源只作参考。

为什么原问题的检索不用在这里再调一遍：
    Plan.queries 第一位已经是原问题（planner.parse_plan 钉死的），这里照单全收。
    如果哪天上游传进来一个没有原问题的 queries 列表，那是上游的问题，
    Retriever 不替它猜 —— 猜错了（比如自动补原问题）反而掩盖了 Planner 的 bug。

为什么证据池要有上限和预算：
    queries 最多 4 条、每条取 k 条，最坏就是 4k 条候选；全塞给 ContextBuilder，
    它也只取 TOP_N=5，多出来的白占去重和排序的时间。池子上限 8 条，是给
    「同小节合并后条数变少」留的余量：合并发生在 ContextBuilder 里，池子只负责
    把强候选交出去；token 预算再兜一层底，防止某条畸形长 chunk 把 prompt 撑爆。

重复 query 不重复检索：
    两条一样的检索式，第二次的结果必然和第一次相同，再调一次检索（含重排）
    纯浪费延迟。同批次内去重，跨轮次（Critic 补查又提了一次老 query）也跳过，
    跳过的记在 skipped 里，轨迹里看得见。

用法（项目根目录，venv 解释器；不调 LLM）：
    python -m src.agent.retriever "问题原文" --query "子问题1" --query "子问题2"
    python -m src.agent.retriever "问题原文" --json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

from ..generate.context import ChunkStore, count_tokens
from .schema import Evidence

ROOT = Path(__file__).resolve().parents[2]
CORPUS_PATH = ROOT / "data" / "corpus.jsonl"

DEFAULT_K = 5                  # 每条检索式取前几条；与单 Agent 基线的 TOP_N 一致
MAX_EVIDENCE = 8               # 证据池上限；合并成节后 ContextBuilder 还会再取 5 条
POOL_BUDGET_TOKENS = 4000      # 池子总 token 上限；正常 8 条远达不到，防畸形长块


@dataclass
class EvidencePool:
    """一次（或跨轮追加后的）检索结果。"""

    evidences: list[Evidence] = field(default_factory=list)
    queries: list[str] = field(default_factory=list)       # 实际检索过的 query，按顺序
    per_query: list[dict] = field(default_factory=list)    # 每条 query 的贡献
    skipped: list[str] = field(default_factory=list)       # 重复而被跳过的 query
    dropped_cap: int = 0                                    # 超过上限被截掉的候选数
    dropped_budget: int = 0                                 # 超 token 预算被丢的条数
    tokens: int = 0                                         # 入池证据的 token 合计

    def hits(self) -> list[tuple[str, float]]:
        """喂给 ContextBuilder.build 的形态：[(chunk_id, score), ...]。"""
        return [(e.chunk_id, e.score) for e in self.evidences]

    @property
    def chunk_ids(self) -> list[str]:
        return [e.chunk_id for e in self.evidences]

    def __len__(self) -> int:
        return len(self.evidences)

    def to_dict(self) -> dict:
        return {
            "queries": list(self.queries),
            "per_query": [dict(x) for x in self.per_query],
            "skipped": list(self.skipped),
            "evidences": [e.to_dict() for e in self.evidences],
            "dropped_cap": self.dropped_cap,
            "dropped_budget": self.dropped_budget,
            "tokens": self.tokens,
        }


def _normalize_queries(queries) -> list[str]:
    """接受 Plan / 字符串 / 字符串列表，洗成保序的非空列表。

    这里不去重：重复项留给 retrieve 统一处理（跳过并记进 skipped），
    在批量内部和跨轮次补查用同一套去重逻辑，轨迹里也能看到被跳过的重复。
    """
    if hasattr(queries, "queries"):          # Plan
        queries = queries.queries
    if isinstance(queries, str):
        queries = [queries]
    return [str(q).strip() for q in (queries or []) if str(q).strip()]


class AgentRetriever:
    """包一层任意有 search(query, k) 的检索器，对外只暴露 retrieve()。

    retriever 可以是 BM25 / 向量 / RRF / Reranker 中的任意一个（签名对齐），
    单测传一个假对象就能离线验证去重和截断，不需要加载模型。
    """

    def __init__(
        self,
        retriever,
        *,
        k: int = DEFAULT_K,
        max_evidence: int = MAX_EVIDENCE,
        budget_tokens: int | None = POOL_BUDGET_TOKENS,
        store: ChunkStore | None = None,
    ):
        if k < 1:
            raise ValueError("k 至少为 1")
        if max_evidence < 1:
            raise ValueError("max_evidence 至少为 1")
        self.retriever = retriever
        self.k = k
        self.max_evidence = max_evidence
        self.budget_tokens = budget_tokens
        self.store = store

    def _chunk_tokens(self, chunk_id: str) -> int:
        if self.store is None:
            return 0
        meta = self.store.get(chunk_id)
        return count_tokens(meta.text) if meta is not None else 0

    def retrieve(self, queries, *, pool: EvidencePool | None = None, k: int | None = None) -> EvidencePool:
        """对 queries 逐条检索并并入证据池；传 pool 表示在已有池子上追加（Critic 补查）。

        不传 pool 就是第一轮；传了 pool 返回的是新对象，旧池子不被改动，
        轨迹里想同时保留「补查前 / 补查后」两份快照时不用深拷贝。
        """
        qs = _normalize_queries(queries)
        if not qs:
            raise ValueError("检索式列表为空")
        k = self.k if k is None else k

        searched = list(pool.queries) if pool else []
        per_query = [dict(x) for x in pool.per_query] if pool else []
        skipped = list(pool.skipped) if pool else []
        candidates: dict[str, Evidence] = (
            {e.chunk_id: e for e in pool.evidences} if pool else {}
        )

        for query in qs:
            if query in searched:
                if query not in skipped:
                    skipped.append(query)
                continue
            hits = list(self.retriever.search(query, k) or [])[:k]
            new = 0
            updated = 0
            for rank, item in enumerate(hits, 1):
                cid, score = str(item[0]), float(item[1])
                old = candidates.get(cid)
                if old is None:
                    candidates[cid] = Evidence(chunk_id=cid, score=score, from_query=query, rank=rank)
                    new += 1
                elif score > old.score:
                    # 同一块被更强的检索式再次召回：覆盖来源，分数取高者
                    candidates[cid] = Evidence(chunk_id=cid, score=score, from_query=query, rank=rank)
                    updated += 1
            searched.append(query)
            per_query.append({"query": query, "returned": len(hits), "new": new, "updated": updated})

        # 确定性：同分按 chunk_id 排，两次调用给出同一个池子
        ordered = sorted(candidates.values(), key=lambda e: (-e.score, e.chunk_id))
        capped = ordered[: self.max_evidence]
        dropped_cap = len(ordered) - len(capped)

        kept: list[Evidence] = []
        used = 0
        dropped_budget = 0
        for ev in capped:
            t = self._chunk_tokens(ev.chunk_id)
            if self.budget_tokens and used + t > self.budget_tokens:
                dropped_budget += 1
                continue
            kept.append(ev)
            used += t

        return EvidencePool(
            evidences=kept,
            queries=searched,
            per_query=per_query,
            skipped=skipped,
            dropped_cap=dropped_cap,
            dropped_budget=dropped_budget,
            tokens=used,
        )


def _build_cli_retriever(mode: str):
    """按 --mode 组装一个检索器（与 scripts/ask.py 同一条路，不另起炉灶）。"""
    from types import SimpleNamespace

    from scripts.eval import build_retriever
    from scripts.search import load_corpus

    ns = SimpleNamespace(mode=mode, k1=1.5, b=0.75, depth=50, rrf_k=60,
                         rebuild=False, rewrite=0, no_title=False)
    rows = load_corpus(CORPUS_PATH)
    retriever = build_retriever(ns, rows, CORPUS_PATH)
    retriever.search("预热", 1)          # 别把模型首次加载算进第一条的检索耗时
    return retriever


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Retriever：多条检索式 -> 去重证据池（不调 LLM）")
    ap.add_argument("question", help="原问题（固定作为第一条检索式）")
    ap.add_argument("--query", action="append", default=[], help="额外检索式，可重复传")
    ap.add_argument("-k", type=int, default=DEFAULT_K, help="每条检索式取前几条")
    ap.add_argument("--max-evidence", type=int, default=MAX_EVIDENCE, help="证据池上限")
    ap.add_argument("--budget", type=int, default=POOL_BUDGET_TOKENS, help="池子 token 预算")
    ap.add_argument("--mode", default="rrf_rerank",
                    choices=("bm25", "vector", "rrf", "rrf_rerank", "rrf_rerank_api"))
    ap.add_argument("--json", action="store_true", help="只输出证据池 JSON")
    args = ap.parse_args(argv)

    store = ChunkStore(CORPUS_PATH)
    retriever = _build_cli_retriever(args.mode)
    agent_retriever = AgentRetriever(
        retriever, k=args.k, max_evidence=args.max_evidence,
        budget_tokens=args.budget, store=store,
    )

    queries = [args.question, *args.query]
    t0 = time.perf_counter()
    pool = agent_retriever.retrieve(queries)
    elapsed = (time.perf_counter() - t0) * 1000

    if args.json:
        print(json.dumps(pool.to_dict(), ensure_ascii=False, indent=2))
        return 0

    print(f"原问题：{args.question}")
    print(f"检索式（{len(pool.queries)} 条有效，{len(pool.skipped)} 条重复跳过）：")
    for i, pq in enumerate(pool.per_query, 1):
        print(f"  {i}. 返回{pq['returned']} 新增{pq['new']} 覆盖{pq['updated']}  {pq['query']}")
    print(f"证据池：{len(pool)} 条 · {pool.tokens} token"
          f" · 超上限丢弃 {pool.dropped_cap} · 超预算丢弃 {pool.dropped_budget}"
          f" · 检索 {elapsed:.0f}ms")
    for i, ev in enumerate(pool.evidences, 1):
        meta = store.get(ev.chunk_id)
        title = meta.title_path if meta is not None else "(语料里找不到)"
        print(f"  {i:2d}. {ev.score:8.4f}  rank={ev.rank}  {ev.chunk_id}")
        print(f"      来源：{ev.from_query}")
        print(f"      标题：{title}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
