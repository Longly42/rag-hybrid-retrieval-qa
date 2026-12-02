"""看拼装结果：一条 query 从「检索」到「prompt」全打印出来，人眼验收用。

为什么要单独一个脚本：
    拼装对不对，机器指标测不出来 —— token 数、条数都对，也可能把证据拼成
    一坨读不懂的东西。唯一可靠的验收方式是把 prompt 原样打出来，人读一遍
    看「只看这段能不能答出答案」。这个脚本就是给这个动作用的。

为什么复用 eval.py 的 build_retriever：
    检索器怎么搭只该有一处定义（和 eval.py 复用 search.py 的 get_index 同理）。
    否则「评测时用 RRF、看 prompt 时用别的组合」，看到的东西和测出来的不是一回事。

用法（项目根目录，venv 解释器）：
    python scripts/show_context.py "json.dumps 中文变反斜杠怎么保留中文"
    python scripts/show_context.py "..." --mode rrf_rerank_api --rewrite 3
    python scripts/show_context.py "..." --n 5 --budget 4000
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.eval import build_retriever  # noqa: E402，检索器组装只此一处
from scripts.search import load_corpus  # noqa: E402
from src.generate.context import ContextBuilder, ChunkStore  # noqa: E402

CORPUS = ROOT / "data" / "corpus.jsonl"


def main() -> None:
    ap = argparse.ArgumentParser(description="打印一条 query 的 context 拼装结果")
    ap.add_argument("query", help="要检索的问题")
    ap.add_argument("--mode", default="rrf_rerank_api",
                    choices=("bm25", "vector", "rrf", "rrf_rerank", "rrf_rerank_api"))
    ap.add_argument("-k", type=int, default=5, help="检索取几条（先于拼装的 n）")
    ap.add_argument("--n", type=int, default=5, help="拼装最多放几条")
    ap.add_argument("--budget", type=int, default=6000, help="prompt 总 token 预算")
    ap.add_argument("--rewrite", type=int, default=0, help="查询改写变体数，0=关")
    args = ap.parse_args()

    # eval.build_retriever 只认这几个字段，用 SimpleNamespace 假扮 argparse
    ns = SimpleNamespace(mode=args.mode, k1=1.5, b=0.75, depth=50, rrf_k=60,
                         rebuild=False, rewrite=args.rewrite, no_title=False)
    rows = load_corpus(CORPUS)
    retriever = build_retriever(ns, rows, CORPUS)

    hits = retriever.search(args.query, max(args.k, args.n))
    asm = ContextBuilder(ChunkStore(CORPUS), n=args.n, budget=args.budget).build(args.query, hits)

    print("=" * 72)
    print(f"query: {args.query}")
    print(f"模式 : {args.mode}" + (f" + 改写 {args.rewrite}" if args.rewrite else ""))
    print("=" * 72)
    print(asm.prompt)
    print("=" * 72)
    print(asm.stats())
    print(f"序号映射（给引用校验用）：{asm.by_index}")
    for s in asm.sources:
        flag = " [截断]" if s.truncated else ""
        print(f"  [{s.idx}] {s.score:.4f} {s.tokens:>4}tok{flag} "
              f"{len(s.chunk_ids)}块 {s.title_path[:38]}")
        print(f"       {s.chunk_id}")
        print(f"       {s.url}")
    if asm.dropped:
        print("被丢弃：")
        for d in asm.dropped:
            print(f"  - {d['reason']:<16} {d['chunk_id']}")


if __name__ == "__main__":
    main()
