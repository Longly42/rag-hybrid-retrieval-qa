"""流式链路的终端验收器：把事件流按前端会看到的样子打出来。

为什么要有它（而不是等接口写完直接开浏览器）：
    接口层出问题时，症状永远是「浏览器里没反应」，然后要猜三件事：
    SSE 格式写错了、后端没 flush、还是模型真的没吐字。
    这个脚本只消费 stream_answer() 的事件，把 HTTP 那一层整个排除掉 ——
    它跑通，问题就一定在服务层；它跑不通，就别急着写前端。

为什么它顺带是性能基线：
    每条事件的 t_ms 都打出来，和 tmp/probe_stream.py 那组历史数字
    （首思考 0.87s / 首正文 3.61s / 结束 4.90s）一对，就知道有没有退化。
    延迟变慢往往是 prompt 变长或语料重切导致的，不该等上线后才发现。

用法（项目根目录，venv 解释器）：
    python scripts/ask_stream.py "DEBUG 改成 False 之后报 DisallowedHost 怎么回事"
    python scripts/ask_stream.py "如何用 Rust 写一个 web 服务"      # 应流式拒答
    python scripts/ask_stream.py "..." --events                     # 只看事件序列
    python scripts/ask_stream.py "..." --no-thinking                # 不显示思考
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
from src.generate.context import ChunkStore, ContextBuilder  # noqa: E402
from src.generate.stream import stream_answer  # noqa: E402

CORPUS = ROOT / "data" / "corpus.jsonl"
BAR = "─" * 72


def brief(ev) -> str:
    """--events 模式下每个事件压成一行，用来看结构而不是看内容。"""
    d = ev.data
    if ev.kind == "sources":
        return f"{len(d['items'])} 条 · prompt {d['prompt_tokens']} token"
    if ev.kind in ("thinking", "delta"):
        s = d.get("delta") or d.get("text") or ""
        return repr(s[:40])
    if ev.kind == "done":
        return (f"引用 {d['citations']} · 非法 {d['invalid']} · "
                f"拒答 {d['refused']} · 截断 {d['truncated']} · {d['total_ms']}ms")
    if ev.kind == "error":
        return f"{d['stage']}: {d['message']}"
    return ""


def render(asm, events) -> None:
    """按真实前端的阅读顺序打印：材料 → 思考 → 正文 → 统计。"""
    phase = ""
    for ev in events:
        k, d = ev.kind, ev.data
        t = (d.get("t_ms") or 0) / 1000

        if k == "sources":
            print(f"── 材料 {len(d['items'])} 条（{t:.2f}s · "
                  f"prompt {d['prompt_tokens']} token）")
            for it in d["items"]:
                trunc = "（截断）" if it["truncated"] else ""
                print(f"  [{it['idx']}] {it['title'] or '(无标题)'}{trunc}")
                if it["url"]:
                    print(f"      {it['url']}")
            phase = k

        elif k == "thinking":
            if phase != "thinking":
                print(f"\n── 思考（{t:.2f}s 起）")
                phase = "thinking"
            print(d["delta"], end="", flush=True)

        elif k == "delta":
            if phase != "delta":
                print(f"\n\n── 回答（{t:.2f}s 起）")
                phase = "delta"
            print(d["text"], end="", flush=True)

        elif k == "error":
            print(f"\n\n[失败 · {d['stage']}] {d['message']}")
            if d.get("thinking_chars"):
                print(f"    思考已产生 {d['thinking_chars']} 字，正文 0 字 —— "
                      f"先把 max_tokens 往上调再重试")

        elif k == "done":
            print("\n\n" + BAR)
            if d["refused"]:
                # 拒答是有引用也可能出现的（12 条负样本里 6 条是「拒答 + 说明材料
                # 讲的是别的」），所以不能靠「有没有引用」反推，要单独标出来
                print("[拒答] 材料不足，前端该显示成「未找到相关文档」而不是报错")
            if d["citations"]:
                print("引用 " + " ".join(f"[{i}]" for i in d["citations"]))
            if d["invalid"]:
                print(f"[!] 编造编号 {d['invalid']}（材料只有 1~{len(d['sources'])}）")
            if d["truncated"]:
                print("[!] 被 max_tokens 截断，结尾不完整")
            if d["interrupted"]:
                print(f"[!] 流中断：{d['interrupted']}（已收到的正文保留）")
            if d.get("error") == "no_context":
                print("[!] 检索没拿到任何证据，直接拒答，没有调用模型")
            print(f"\n首思考 {d['first_token_ms']}ms · 首正文 {d['first_content_ms']}ms")
            print(f"生成 {d['gen_ms']}ms · 总计 {d['total_ms']}ms · "
                  f"思考 {d['thinking_chars']} 字")
            print(f"{asm.stats()} · 模型 {d['model']}")


def main() -> None:
    ap = argparse.ArgumentParser(description="流式问答：检索 → 拼装 → 流式生成")
    ap.add_argument("query", help="用户问题")
    ap.add_argument("--mode", default="rrf_rerank",
                    choices=("bm25", "vector", "rrf", "rrf_rerank", "rrf_rerank_api"))
    ap.add_argument("-k", type=int, default=5, help="检索取几条")
    ap.add_argument("--n", type=int, default=5, help="拼装最多放几条")
    ap.add_argument("--budget", type=int, default=6000, help="prompt token 预算")
    ap.add_argument("--max-tokens", type=int, default=None, help="答案 token 上限")
    ap.add_argument("--no-thinking", action="store_true", help="不显示思考流")
    ap.add_argument("--events", action="store_true",
                    help="只打事件序列（时间 + 类型 + 摘要），做结构验收用")
    args = ap.parse_args()

    ns = SimpleNamespace(mode=args.mode, k1=1.5, b=0.75, depth=50, rrf_k=60,
                         rebuild=False, rewrite=0, no_title=False)
    retriever = build_retriever(ns, load_corpus(CORPUS), CORPUS)
    builder = ContextBuilder(ChunkStore(CORPUS), n=args.n, budget=args.budget)

    # 预热：向量模型首次加载约 10s，不预热会把这段算进第一条真实 query
    retriever.search("预热", 1)

    t0 = time.perf_counter()
    hits = retriever.search(args.query, max(args.k, args.n))
    t_ret = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    asm = builder.build(args.query, hits)
    t_ctx = (time.perf_counter() - t0) * 1000

    print(f"\n问题：{args.query}")
    print(f"检索 {t_ret:.0f}ms · 拼装 {t_ctx:.1f}ms（这段是 SSE 里的静默期）\n")

    kw: dict = {"emit_thinking": not args.no_thinking}
    if args.max_tokens is not None:
        kw["max_tokens"] = args.max_tokens

    events = stream_answer(asm, **kw)

    if args.events:
        for ev in events:
            print(f"[{ev.data.get('t_ms') or 0:>9.1f}ms] {ev.kind:<9} {brief(ev)}")
    else:
        render(asm, events)


if __name__ == "__main__":
    main()
