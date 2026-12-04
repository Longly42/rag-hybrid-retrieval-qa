"""生成层评测：量「引用命中率」「引用合法率」「负样本拒答率」。

为什么用「引用命中率」当生成层的核心指标：
    答案对不对要靠人判或者 LLM-as-judge，两者都不便宜且不稳定；但「模型引
    的那几块，是不是真的包含 gold」是可以自动算的，而且它同时反映两件事：
    检索有没有把对的证据送进去、模型有没有引到点子上。它不能证明答案正确，
    但能证明答案有据可查 —— 这正是 RAG 相对纯 LLM 的唯一卖点。

为什么还要单独统计「非法引用」：
    模型编编号（材料只到 [5]，它写 [7]）是最难被用户发现的错误，因为长得
    跟正常引用一模一样。这个数字必须单独看，不能被平均指标盖住。

为什么负样本必须单独算、不能混进正样本分母（2026-12-04 起）：
    120 题里有 12 条 negative —— 语料里确实没有答案，正确表现是「拒答」而不是
    「引用命中」。混进来算的话它们的 ok 恒为 False，引用命中率会被平白拉低，
    拉低多少只取决于负样本占多少，跟生成质量毫无关系，指标立刻失去可比性。
    所以正样本报命中率，负样本报拒答率，两把尺子分开。

为什么拒答判定看「开头 60 字」而不是「全文出现」：
    实测负样本上模型答的是「文档中未涉及。材料仅包含 Vue 异步组件 [1][2]…
    没有 Go 的 context 内容」—— 既拒了答又说明为什么拒，对用户比光秃秃一句
    「未涉及」更有用。原来「有引用就不算拒答」的口径把它判成硬答，12 条里
    误判了 7 条。但也不能放宽到「全文出现就算」：那样先正经答一大段、末尾补
    一句「文档中未涉及」就能骗过判定。所以取「话术在开头」。

用法：
    python scripts/eval_gen.py --only neg      # 只跑负样本，12 条约 1 分钟
    python scripts/eval_gen.py --only pos      # 只跑正样本
    python scripts/eval_gen.py --limit 5       # 先试 5 题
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
    ap.add_argument("--only", choices=("all", "pos", "neg"), default="all",
                    help="只跑正样本 / 只跑负样本。负样本用来看拒答能力，"
                         "12 条约 1.5 分钟，调 prompt 时用这个循环最快")
    args = ap.parse_args()

    items = load_eval(Path(args.eval))
    if args.only == "pos":
        items = [it for it in items if not it.get("negative")]
    elif args.only == "neg":
        items = [it for it in items if it.get("negative")]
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
        is_neg = bool(it.get("negative"))
        # 检索这一层有没有把 gold 送进候选池。
        # 这个字段是为了把「模型该答没答」和「检索压根没找到」分开 —— 两者在
        # 「正样本误拒」里长得一模一样，但一个是 prompt/模型问题，一个是检索问题，
        # 修法完全不同。q005/q012 就是典型的后者：材料没进 prompt，拒答才是正确行为。
        ret_ok = bool({cid for cid, _ in hits} & gold)
        rows.append({
            "qid": it["qid"],
            "kind": it.get("kind", ""),
            "neg": is_neg,                     # 负样本：正确表现是拒答，不是引用命中
            "neg_type": it.get("neg_type", ""),
            "ret_ok": ret_ok,                  # 检索候选里有没有 gold
            "ok": bool(cited & gold),          # 引用的块里有 gold（负样本恒为 False）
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
            # 存原文，否则事后只能看到「硬答」两个字，没法判断到底是真硬答
            # 还是措辞没命中固定话术 —— 调 prompt 时全靠这段文本复盘
            "text": ans.text[:800],
        })
        r = rows[-1]
        if is_neg:
            # 负样本只有两种结果：老实拒答，或者拿不相关材料硬编一个答案
            flag = "拒答" if r["refused"] else "硬答"
        else:
            flag = "命中" if r["ok"] else ("节中" if r["sec_ok"] else "未中")
        print(f"{it['qid']}  {it.get('kind',''):10s} {flag}  引用{len(ans.citations)} "
              f"非法{len(ans.invalid)}"
              f"{' [截断]' if r['trunc'] else ''}"
              f"{' [ERR]' if ans.error else ''}  "
              f"{t_ret:.0f}+{t_ctx:.0f}+{t_gen:.0f}ms")

    # ---- 汇总 ----
    # 正样本和负样本的口径完全不同，不能混进同一个分母：
    #   正样本量「引到 gold 没有」，负样本量「有没有老实拒答」。
    # 混在一起会把拒答率掺进引用命中率里，两个数字都变得无法解释；
    # 而且负样本的 ok 恒为 False，会把引用命中率平白拉低，低多少取决于
    # 负样本的比例 —— 那和生成质量无关。
    n = len(rows)
    pos = [r for r in rows if not r["neg"]]
    neg = [r for r in rows if r["neg"]]
    tot = [r["t_ret"] + r["t_ctx"] + r["t_gen"] for r in rows]

    print("\n" + "=" * 62)
    print(f"条数 {n}" + (f"（正样本 {len(pos)} / 负样本 {len(neg)}）" if neg else ""))

    if pos:
        p = len(pos)
        ok = sum(r["ok"] for r in pos)
        sec_ok = sum(r["sec_ok"] for r in pos)
        legal = sum(1 for r in pos if r["bad"] == 0)
        print(f"引用命中率   {ok / p:.4f}   （{ok}/{p} 题：引用的块里含 gold）")
        print(f"节级引用命中 {sec_ok / p:.4f}   （{sec_ok}/{p} 题：引到同一小节即可）")
        print(f"引用合法率   {legal / p:.4f}   （{legal}/{p} 题没有编造编号，只在正样本上算）")
        # 正样本拒答要拆两半看：检索给了 gold 还拒 = 真误拒（模型的锅）；
        # 检索本来就没捞到 gold = 拒答才是正确行为（检索的锅，修法完全不同）
        refused_pos = [r for r in pos if r["refused"]]
        wrongly = [r for r in refused_pos if r["ret_ok"]]
        nocontext = [r for r in refused_pos if not r["ret_ok"]]
        id_wrong = ("：" + " ".join(r["qid"] for r in wrongly)) if wrongly else ""
        id_noc = ("：" + " ".join(r["qid"] for r in nocontext)) if nocontext else ""
        print(f"正样本拒答   {len(refused_pos)}/{p}"
              f"（真误拒 {len(wrongly)}{id_wrong}"
              f" / 检索无 gold 故拒答正确 {len(nocontext)}{id_noc}）")

    if neg:
        q = len(neg)
        hit_ref = sum(r["refused"] for r in neg)
        clean = sum(1 for r in neg if r["refused"] and r["cites"] == 0)
        hard = [r for r in neg if not r["refused"] and not r["err"]]
        print(f"负样本拒答   {hit_ref / q:.4f}   （{hit_ref}/{q} 题老实拒答，知识库里确实没有答案）")
        print(f"  其中零引用 {clean}/{q}   （其余是「拒答 + 顺带说明材料讲的是别的」，不算问题）")
        if hard:
            print(f"  ⚠ 硬答 {len(hard)}/{q}：{' '.join(r['qid'] for r in hard)}")
            print(f"    （这类是「材料不相关但照样编了答案」，比引用命中率低更严重）")

    trunc = sum(r["trunc"] for r in rows)
    err = sum(1 for r in rows if r["err"])
    print(f"截断 {trunc}/{n} · 失败 {err}/{n}")
    print(f"延迟 中位 {statistics.median(tot):.0f}ms  "
          f"（检索 {statistics.median([r['t_ret'] for r in rows]):.0f} / "
          f"拼装 {statistics.median([r['t_ctx'] for r in rows]):.1f} / "
          f"生成 {statistics.median([r['t_gen'] for r in rows]):.0f}）")
    print(f"prompt 中位 {int(statistics.median([r['tok'] for r in rows]))} token "
          f"· 本轮总计 {sum(r['tok'] for r in rows) / 1000:.1f}k token 输入")
    print(f"墙钟 {(time.perf_counter() - t_all) / 60:.1f} 分钟")
    print("=" * 62)

    # 按 kind 看引用命中，跟检索层的分组表对齐着读（只统计正样本）
    if pos:
        by_kind: dict[str, list[tuple[bool, bool]]] = {}
        for r in pos:
            by_kind.setdefault(r["kind"], []).append((r["ok"], r["sec_ok"]))
        print("按 kind 分组（正样本，chunk 级 / 节级 引用命中率）：")
        for k, v in sorted(by_kind.items()):
            c = sum(x[0] for x in v)
            s = sum(x[1] for x in v)
            print(f"  {k:10s} {c / len(v):.3f} / {s / len(v):.3f}   ({c}/{len(v)}, {s}/{len(v)})")

    # 负样本不分组（12 条分四组每组才 3 条，均值没有意义），逐条点名更有用
    if neg:
        print("\n负样本逐条（期望：拒答且零引用）：")
        for r in neg:
            mark = "✓ 拒答" if r["refused"] else ("✗ 硬答" if not r["err"] else "✗ 失败")
            print(f"  {r['qid']:6s} {r['kind']:10s} {mark}   引用{r['cites']} "
                  f"非法{r['bad']}" + (f"  {r['err'][:40]}" if r["err"] else ""))

    # 落盘：以后想换口径重算（比如只算 identifier、剔除多答案题），不必重新调模型
    if args.save:
        out = Path(args.save)
        with out.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"\n逐题明细已存：{out}")


if __name__ == "__main__":
    main()
