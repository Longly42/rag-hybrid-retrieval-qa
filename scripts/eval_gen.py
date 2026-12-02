"""生成层评测：60 题跑一遍，量「引用命中率」和「引用合法率」。

为什么用「引用命中率」当生成层的核心指标：
    答案对不对要靠人判或者 LLM-as-judge，两者都不便宜且不稳定；但「模型引
    的那几块，是不是真的包含 gold」是可以自动算的，而且它同时反映两件事：
    检索有没有把对的证据送进去、模型有没有引到点子上。它不能证明答案正确，
    但能证明答案有据可查 —— 这正是 RAG 相对纯 LLM 的唯一卖点。

为什么还要单独统计「非法引用」：
    模型编编号（材料只到 [5]，它写 [7]）是最难被用户发现的错误，因为长得
    跟正常引用一模一样。这个数字必须单独看，不能被平均指标盖住。

为什么拒答只统计、不判对错：
    现在的 60 题全是「语料里有答案」的题，正常应全部作答。拒答率高说明
    prompt 或证据有问题；拒答率为 0 不代表拒答能力正确 —— 那个要单独的
    噪声题集（下一步做）。

用法：
    python scripts/eval_gen.py --limit 5        # 先试 5 题
    python scripts/eval_gen.py --mode rrf_rerank_api
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.eval import build_retriever, load_eval  # noqa: E402
from scripts.search import load_corpus  # noqa: E402
from src.generate.answer import generate  # noqa: E402
from src.generate.context import ChunkStore, ContextBuilder  # noqa: E402
CORPUS = ROOT / "data" / "corpus.jsonl"
EVAL = ROOT / "data" / "eval" / "qa.jsonl"


def main() -> None:
    ap = argparse.ArgumentParser(description="生成层评测：引用命中率 / 引用合法率 / 延迟")
    ap.add_argument("--mode", default="rrf_rerank",
                    choices=("bm25", "vector", "rrf", "rrf_rerank", "rrf_rerank_api"),
                    help="rrf_rerank_api 需要 RERANK_API_KEY，没配时会降级为初筛名次")
    ap.add_argument("--eval", default=str(EVAL))
    ap.add_argument("--limit", type=int, default=0, help="只跑前 N 题（试跑用）")
    ap.add_argument("--n", type=int, default=5, help="拼装最多放几条")
    ap.add_argument("--budget", type=int, default=6000)
    ap.add_argument("--rewrite", type=int, default=0)
    ap.add_argument("--max-tokens", type=int, default=None)
    ap.add_argument("--save", default="", help="把逐题明细存成 jsonl，便于事后换口径重算")
    args = ap.parse_args()

    items = load_eval(Path(args.eval))
    if args.limit:
        items = items[:args.limit]

    ns = SimpleNamespace(mode=args.mode, k1=1.5, b=0.75, depth=50, rrf_k=60,
                         rebuild=False, rewrite=args.rewrite, no_title=False)
    corpus_rows = load_corpus(CORPUS)
    retriever = build_retriever(ns, corpus_rows, CORPUS)
    # 节级口径：同一小节（doc_id + title_path）算命中。与检索层 eval.py 的双口径一致
    sec_of = {r["chunk_id"]: (r["doc_id"], r.get("title_path", "")) for r in corpus_rows}
    store = ChunkStore(CORPUS)
    builder = ContextBuilder(store, n=args.n, budget=args.budget)
    retriever.search("预热", 1)          # 别把向量模型首次加载算进第一条的检索耗时

    kw = {"max_tokens": args.max_tokens} if args.max_tokens else {}

    rows: list[dict] = []
    t_all = time.perf_counter()
    for it in items:
        t0 = time.perf_counter()
        hits = retriever.search(it["query"], max(args.n, 5))
        t_ret = (time.perf_counter() - t0) * 1000
        t0 = time.perf_counter()
        asm = builder.build(it["query"], hits)
        t_ctx = (time.perf_counter() - t0) * 1000
        ans = generate(asm, **kw)
        t_gen = ans.latency_ms

        gold = set(it["relevant"])
        cited = set(ans.chunk_ids)
        # 节级口径：模型引的块跟 gold 同属一小节，就算「位置对、块不同」
        gold_secs = {sec_of[g] for g in gold if g in sec_of}
        cited_secs = {sec_of[c] for c in cited if c in sec_of}
        rows.append({
            "qid": it["qid"],
            "kind": it.get("kind", ""),
            "ok": bool(cited & gold),          # 引用的块里有 gold
            "sec_ok": bool(gold_secs & cited_secs),
            "cited": sorted(cited),
            "gold": sorted(gold),
            "cites": len(ans.citations),
            "bad": len(ans.invalid),
            "refused": ans.refused,
            "trunc": ans.finish_reason == "length",
            "err": ans.error,
            "t_ret": t_ret, "t_ctx": t_ctx, "t_gen": t_gen,
            "tok": asm.tokens_total,
        })
        flag = "命中" if rows[-1]["ok"] else ("节中" if rows[-1]["sec_ok"] else "未中")
        print(f"{it['qid']}  {it.get('kind',''):10s} {flag}  引用{len(ans.citations)} "
              f"非法{len(ans.invalid)} {'拒答' if ans.refused else ''}"
              f"{' [截断]' if rows[-1]['trunc'] else ''}"
              f"{' [ERR]' if ans.error else ''}  "
              f"{t_ret:.0f}+{t_ctx:.0f}+{t_gen:.0f}ms")

    # ---- 汇总 ----
    n = len(rows)
    ok = sum(r["ok"] for r in rows)
    sec_ok = sum(r["sec_ok"] for r in rows)
    legal = sum(1 for r in rows if r["bad"] == 0)
    refused = sum(r["refused"] for r in rows)
    trunc = sum(r["trunc"] for r in rows)
    err = sum(1 for r in rows if r["err"])
    tot = [r["t_ret"] + r["t_ctx"] + r["t_gen"] for r in rows]
    print("\n" + "=" * 62)
    print(f"条数 {n}")
    print(f"引用命中率   {ok / n:.4f}   （{ok}/{n} 题：引用的块里含 gold）")
    print(f"节级引用命中 {sec_ok / n:.4f}   （{sec_ok}/{n} 题：引到同一小节即可）")
    print(f"引用合法率   {legal / n:.4f}   （{legal}/{n} 题没有编造编号）")
    print(f"拒答         {refused}/{n} · 截断 {trunc}/{n} · 失败 {err}/{n}")
    print(f"延迟 中位 {statistics.median(tot):.0f}ms  "
          f"（检索 {statistics.median([r['t_ret'] for r in rows]):.0f} / "
          f"拼装 {statistics.median([r['t_ctx'] for r in rows]):.1f} / "
          f"生成 {statistics.median([r['t_gen'] for r in rows]):.0f}）")
    print(f"prompt 中位 {int(statistics.median([r['tok'] for r in rows]))} token "
          f"· 本轮总计 {sum(r['tok'] for r in rows) / 1000:.1f}k token 输入")
    print(f"墙钟 {(time.perf_counter() - t_all) / 60:.1f} 分钟")
    print("=" * 62)

    # 按 kind 看引用命中，跟检索层的分组表对齐着读
    by_kind: dict[str, list[tuple[bool, bool]]] = {}
    for r in rows:
        by_kind.setdefault(r["kind"], []).append((r["ok"], r["sec_ok"]))
    print("按 kind 分组（chunk 级 / 节级 引用命中率）：")
    for k, v in sorted(by_kind.items()):
        c = sum(x[0] for x in v)
        s = sum(x[1] for x in v)
        print(f"  {k:10s} {c / len(v):.3f} / {s / len(v):.3f}   ({c}/{len(v)}, {s}/{len(v)})")

    # 落盘：以后想换口径重算（比如只算 identifier、剔除多答案题），不必重新调模型
    if args.save:
        out = Path(args.save)
        with out.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"\n逐题明细已存：{out}")


if __name__ == "__main__":
    main()
