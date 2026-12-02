"""一条命令跑完整链路：问题 → 检索 → 拼装 → 生成 → 带引用的答案。

为什么要有这个脚本（而不是直接写接口）：
    它是整条链路的「人工验收器」。接口之前先把 CLI 跑顺，问题会暴露在最便宜
    的地方：召回没中、证据拼歪、引用是编的、拒答不触发 —— 这些在终端里一眼
    能看出来，套上一层 HTTP 之后每调一次都要开浏览器。
    另外它天然给出三段耗时，为后面 SSE 接口的性能预算提供基线。

用法（项目根目录，venv 解释器）：
    python scripts/ask.py "DEBUG 改成 False 之后报 DisallowedHost 怎么回事"
    python scripts/ask.py "..." --mode rrf_rerank_api --rewrite 3 --prompt
    python scripts/ask.py "如何用 Rust 写一个 web 服务"      # 应触发拒答
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.eval import build_retriever  # noqa: E402，检索器组装只此一处
from scripts.search import load_corpus  # noqa: E402
from src.generate.answer import generate  # noqa: E402
from src.generate.context import ChunkStore, ContextBuilder  # noqa: E402

CORPUS = ROOT / "data" / "corpus.jsonl"


def main() -> None:
    ap = argparse.ArgumentParser(description="端到端问答：检索 → 拼装 → 生成")
    ap.add_argument("query", help="用户问题")
    ap.add_argument("--mode", default="rrf_rerank",
                    choices=("bm25", "vector", "rrf", "rrf_rerank", "rrf_rerank_api"),
                    help="rrf_rerank_api 需要 RERANK_API_KEY，没配时会降级为初筛名次")
    ap.add_argument("-k", type=int, default=5, help="检索取几条")
    ap.add_argument("--n", type=int, default=5, help="拼装最多放几条")
    ap.add_argument("--budget", type=int, default=6000, help="prompt token 预算")
    ap.add_argument("--rewrite", type=int, default=0, help="查询改写变体数，0=关")
    ap.add_argument("--prompt", action="store_true", help="同时打印拼好的 prompt")
    ap.add_argument("--temperature", type=float, default=None)
    ap.add_argument("--max-tokens", type=int, default=None, help="答案 token 上限，默认 2000")
    args = ap.parse_args()

    ns = SimpleNamespace(mode=args.mode, k1=1.5, b=0.75, depth=50, rrf_k=60,
                         rebuild=False, rewrite=args.rewrite, no_title=False)
    retriever = build_retriever(ns, load_corpus(CORPUS), CORPUS)
    store = ChunkStore(CORPUS)
    builder = ContextBuilder(store, n=args.n, budget=args.budget)

    # 先预热一次：向量编码模型首次加载约 10s，不预热的话这笔开销会记在
    # 第一条真实 query 的「检索」耗时里，让人误以为检索很慢（eval.py 同理）
    retriever.search("预热", 1)

    t0 = time.perf_counter()
    hits = retriever.search(args.query, max(args.k, args.n))
    t_ret = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    asm = builder.build(args.query, hits)
    t_ctx = (time.perf_counter() - t0) * 1000

    kw: dict = {}
    if args.temperature is not None:
        kw["temperature"] = args.temperature
    if args.max_tokens is not None:
        kw["max_tokens"] = args.max_tokens
    t0 = time.perf_counter()
    ans = generate(asm, **kw)
    t_gen = (time.perf_counter() - t0) * 1000

    if args.prompt:
        print("=" * 72)
        print(asm.prompt)
        print("=" * 72)

    print(f"\n问题：{args.query}\n")
    print("─" * 72)
    if ans.error:
        print(f"[生成失败] {ans.error}")
    elif ans.refused:
        print(f"[拒答] {ans.text}")
    else:
        print(ans.text)

    if ans.citations:
        print("\n── 引用 " + "─" * 62)
        by_idx = {s.idx: s for s in asm.sources}
        for i in ans.citations:
            s = by_idx.get(i)
            if s:
                print(f"[{i}] {s.title_path or '(无标题)'}")
                print(f"    {s.url}")
    if ans.invalid:
        print(f"\n[!] 模型编造了不存在的编号：{ans.invalid}（材料只有 1~{len(asm.sources)}）")
    if ans.finish_reason == "length":
        print("\n[!] 答案被 max_tokens 截断（结尾不完整），调大 --max-tokens 或让模型简短些")

    print("\n── 统计 " + "─" * 62)
    print(f"检索 {t_ret:.0f}ms · 拼装 {t_ctx:.1f}ms · 生成 {t_gen:.0f}ms "
          f"· 总计 {t_ret + t_ctx + t_gen:.0f}ms")
    print(f"{asm.stats()} · 引用 {len(ans.citations)} 个 · 模型 {ans.model}")


if __name__ == "__main__":
    main()
