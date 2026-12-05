"""context 拼装：把检索结果变成「能答题的 prompt」。

为什么单独成一层，而不是塞进生成函数里：
    检索层返回的是 (chunk_id, score)，生成层要的是文本，中间这层如果随手
    写在生成函数里，会有四个没人管的问题：预算超了没人知道、重复块挤占
    位置、引用编号和 chunk_id 的映射丢了、顺序靠分数降序导致最强证据被埋。
    所以它输出的是一个**带映射的对象**，不是一个字符串 —— 字符串丢信息，
    对象才留得下从 [1] 反查回 url 的溯源链。

五个决定（就是下面这五个常量，改它们比改逻辑安全）：
    1. 取几条      TOP_N=5。再多就混噪音，再少证据不够
    2. 预算        BUDGET_TOKENS=6000，单条 PER_ITEM_TOKENS=1200
    3. 顺序        分数降序选出，呈现时把第 2 强的挪到末尾（lost in the middle）
    4. 重复        同 doc_id + title_path 的块合并为一条
    5. 超预算      整条丢弃，不截半句（截半句模型会顺着补，还挂着引用编号）

第六个决定（多轮对话，2026-12-05 新增）：
    只带最近 2 轮、答案截 200 字，前文插在【材料】之后、【问题】之前。
    为什么是这个位置：模型对首尾利用率高、中间最弱，而指代消解（「那怎么配」）
    靠的是离问题近，所以前文贴着问题放；放最前面会被几千 token 的证据冲掉。
    为什么不带历史时行为要一模一样：eval_gen.py 那 120 题基线全靠这里的 prompt，
    多一个换行 token 数就变、证据就可能少放一条。history=None 时 prompt
    逐字节不变，这一点由 tmp/prompt_snapshot.py 的哈希守着。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CORPUS_PATH = ROOT / "data" / "corpus.jsonl"

TOP_N = 5
BUDGET_TOKENS = 6000          # 证据+指令+问题的总预算，答案空间另算
PER_ITEM_TOKENS = 1200        # 单条上限；p90 chunk 才 276 token，正常触发不到
MERGE_SECTIONS = True         # 同小节相邻块合并

# ---- 多轮对话 ----
# 为什么这么小：前文不是主证据，它只用来解决「那」「它」「还」这类指代。
# 带 5 轮会让 prompt 从 1650 token 涨到 4000+，6000 的预算下证据会被挤掉两条，
# 而检索命中率对证据条数极敏感（见 experiments.md 里 top_n 那组对照）。
HISTORY_MAX_MSGS = 4          # 2 轮问答
HISTORY_ANSWER_CHARS = 200    # 单条历史答案截断，完整答案前端有，模型不需要
HISTORY_MAX_TOKENS = 1000     # 前文总预算；超了从最早的一轮开始丢

SYSTEM_PROMPT = """你是技术文档问答助手。只依据【材料】里的内容回答，不要使用材料之外的知识。
每条结论后面必须用 [序号] 标注来源，例如：把参数设为 False 即可 [2]。
材料不足以回答时，直接回答「文档中未涉及」，不要推测，也不要凭印象补全。"""


# ---------------- token 计数 ----------------
# 为什么不用 len(text)：
#     中文一个字算 1 token 还是 0.6 token，差 40%，6000 的预算会直接算崩。
# 为什么优先 tiktoken：
#     百炼模型的分词器不公开，cl100k_base 是公开可用的最接近替代；
#     装在环境里就自动用，没装按下面这条经验公式估，方向偏保守（宁可多算）。
try:
    import tiktoken

    _ENC = tiktoken.get_encoding("cl100k_base")
except Exception:                    # 没装 tiktoken：走估算，不报错
    _ENC = None


def count_tokens(text: str) -> int:
    """估一段文本的 token 数。ASCII 约 4 字符/token，非 ASCII 约 1.5 字符/token。"""
    if not text:
        return 0
    if _ENC is not None:
        return len(_ENC.encode(text))
    ascii_n = sum(1 for ch in text if ord(ch) < 128)
    return int(ascii_n / 4 + (len(text) - ascii_n) / 1.5) + 1


# ---------------- 数据结构 ----------------
@dataclass
class ChunkMeta:
    chunk_id: str
    doc_id: str
    title_path: str
    text: str
    url: str
    char_len: int


@dataclass
class Source:
    """一条进入 prompt 的证据。idx 就是模型要引用的 [序号]。"""
    idx: int
    chunk_id: str                  # 主块：合并时取命中的第一个
    chunk_ids: list[str]           # 合并进来的一整节，按原顺序
    title_path: str
    url: str
    score: float
    tokens: int
    truncated: bool = False


@dataclass
class Assembled:
    prompt: str
    sources: list[Source]
    dropped: list[dict]            # 被丢掉的候选：{"chunk_id", "reason"}
    tokens_total: int
    tokens_evidence: int
    budget: int = BUDGET_TOKENS
    tokens_history: int = 0        # 前文占了多少 token；单轮问答时为 0

    @property
    def by_index(self) -> dict[int, str]:
        """[序号] -> chunk_id。生成层拿它校验模型引用是否合法。"""
        return {s.idx: s.chunk_id for s in self.sources}

    def stats(self) -> str:
        """一行摘要，打印用：拼了几条、丢了几条、花了多少预算。"""
        used = f"{len(self.sources)}/{len(self.sources) + len(self.dropped)}"
        hist = f" · 前文 {self.tokens_history} token" if self.tokens_history else ""
        return (f"证据 {used} 条 · 正文 {self.tokens_evidence}/{self.budget} token "
                f"· 全 prompt {self.tokens_total} token{hist}")


class ChunkStore:
    """chunk_id -> 元数据。语料 20MB，加载一次约 1 秒，别在循环里反复读。"""

    def __init__(self, corpus_path: Path = CORPUS_PATH):
        self._d: dict[str, ChunkMeta] = {}
        with corpus_path.open(encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                self._d[r["chunk_id"]] = ChunkMeta(
                    chunk_id=r["chunk_id"],
                    doc_id=r.get("doc_id", ""),
                    title_path=r.get("title_path", "") or "",
                    text=r.get("text", ""),
                    url=r.get("url", ""),
                    char_len=r.get("char_len", len(r.get("text", ""))),
                )

    def get(self, chunk_id: str) -> ChunkMeta | None:
        return self._d.get(chunk_id)

    def __len__(self) -> int:
        return len(self._d)


class ContextBuilder:
    """对外只有 build(query, hits) -> Assembled。

    hits 是检索层原样的 [(chunk_id, score), ...]，不需要先排序 ——
    构造时统一按 (-score, chunk_id) 排一遍，保证同分时结果可复现。
    """

    def __init__(self, store: ChunkStore, n: int = TOP_N,
                 budget: int = BUDGET_TOKENS, per_item: int = PER_ITEM_TOKENS,
                 merge_sections: bool = MERGE_SECTIONS,
                 system: str = SYSTEM_PROMPT):
        self.store = store
        self.n = n
        self.budget = budget
        self.per_item = per_item
        self.merge_sections = merge_sections
        self.system = system

    # --- 内部：多轮前文 ---
    def _history_block(self, history: list[dict] | None) -> str:
        """把前几轮压成一段【前文】。空历史返回空串 —— 这是默认路径不变量。

        history 的形状：[{"role": "user"|"assistant", "content": str}, ...]，
        按时间正序。助手消息里的 [1][2] 编号会被调用方剥掉（新一轮材料重新从
        1 编号，旧编号带进来只会让模型对着错位引用胡说）。
        """
        if not history:
            return ""

        lines: list[str] = []
        for m in history[-HISTORY_MAX_MSGS:]:
            text = (m.get("content") or "").strip()
            if not text:
                continue
            if m.get("role") == "user":
                lines.append(f"问：{text}")
            elif m.get("role") == "assistant":
                if len(text) > HISTORY_ANSWER_CHARS:
                    text = text[:HISTORY_ANSWER_CHARS] + "……"
                lines.append(f"答：{text}")

        if not lines:
            return ""

        block = "\n\n【前文】\n" + "\n".join(lines)
        # 超预算就从最早的一轮开始丢：宁可少带前文，也别让前文把证据挤出去。
        # 一次丢两条（一问一答），否则会出现「只剩一个答」这种没头没尾的前文。
        while count_tokens(block) > HISTORY_MAX_TOKENS and len(lines) > 2:
            lines = lines[2:]
            block = "\n\n【前文】\n" + "\n".join(lines)
        return block

    # --- 内部：同小节合并 ---
    def _merge(self, metas: list[tuple[ChunkMeta, float]]) -> list[dict]:
        """同 doc_id + title_path 的块合成一条。

        为什么不按 doc_id 合并：
            q006/q009/q011/q014 是多答案题，同一篇文档的不同小节各有一条 gold。
            按 doc 去重会把第二条 gold 直接删掉（11-28 试过，Recall 掉到 0.4417）。
            按「文档+小节」合并才安全：同一小节内的块本来就是连续的。
        为什么合并后要按 chunk_id 排序：
            chunk_id 的序号后缀编码了原文顺序（-000、-001…）。合并时如果按
            命中分数排，小节内的正文会被打乱，读起来前后颠倒。
        """
        buckets: dict[tuple[str, str], dict] = {}
        order: list[tuple[str, str]] = []
        for m, score in metas:
            key = (m.doc_id, m.title_path)
            if key in buckets:
                b = buckets[key]
                b["chunk_ids"].append(m.chunk_id)
                b["score"] = max(b["score"], score)
            else:
                buckets[key] = {"chunk_ids": [m.chunk_id], "score": score}
                order.append(key)
        if not self.merge_sections:
            order = order[:]        # 不合并时每个 key 只有一块，行为不变

        out: list[dict] = []
        for key in order:
            b = buckets[key]
            cids = sorted(b["chunk_ids"])
            metas_in = [self.store.get(c) for c in cids]
            metas_in = [m for m in metas_in if m is not None]
            out.append({
                "chunk_id": cids[0],
                "chunk_ids": cids,
                "title_path": metas_in[0].title_path if metas_in else key[1],
                "url": metas_in[0].url if metas_in else "",
                "text": "\n".join(m.text for m in metas_in),
                "score": b["score"],
            })
        return out

    def build(self, query: str, hits: list[tuple[str, float]],
              history: list[dict] | None = None) -> Assembled:
        # 确定性：同分按 chunk_id 排，两次调用必须给出同一个 prompt
        hits = sorted(hits, key=lambda x: (-float(x[1]), x[0]))

        dropped: list[dict] = []

        # 1) 取元数据。语料重切之后 id 可能对不上，跳过而不是抛异常
        metas: list[tuple[ChunkMeta, float]] = []
        for cid, score in hits:
            m = self.store.get(cid)
            if m is None:
                dropped.append({"chunk_id": cid, "reason": "missing"})
                continue
            metas.append((m, float(score)))

        # 2) 同小节合并（合并后条数可能变少，这是预期的）
        items = self._merge(metas) if self.merge_sections else [
            {"chunk_id": m.chunk_id, "chunk_ids": [m.chunk_id],
             "title_path": m.title_path, "url": m.url, "text": m.text, "score": s}
            for m, s in metas
        ]

        # 3) 截到 n 条
        for it in items[self.n:]:
            dropped.append({"chunk_id": it["chunk_id"], "reason": "beyond_top_n"})
        items = items[:self.n]

        # 4) 单条超长：这里才允许截断，并且必须留标记
        for it in items:
            t = count_tokens(it["text"])
            it["truncated"] = False
            if t > self.per_item:
                # 按 token 比例粗截，再从尾部找一个换行，别把代码块切在中间
                keep = int(len(it["text"]) * self.per_item / t)
                cut = it["text"][:keep]
                nl = cut.rfind("\n")
                it["text"] = (cut[:nl] if nl > keep * 0.6 else cut).rstrip()
                it["truncated"] = True
                dropped.append({"chunk_id": it["chunk_id"], "reason": "item_truncated"})

        # 5) 预算：整条丢弃，不截半句。丢掉的槽位让后面的候选补（continue 不是 break）
        #    前文也计入 overhead —— 它和证据抢的是同一份预算，不算进来必然超支。
        #    history=None 时 hist_block 是空串、count_tokens 返回 0，这条路径
        #    与加多轮之前完全等价（由 tmp/prompt_snapshot.py 的哈希守着）。
        hist_block = self._history_block(history)
        overhead = (count_tokens(self.system) + count_tokens(query) + 40
                    + count_tokens(hist_block))
        avail = max(self.budget - overhead, 0)
        used = 0
        kept: list[dict] = []
        for it in items:
            t = count_tokens(it["text"])
            if used + t > avail:
                dropped.append({"chunk_id": it["chunk_id"], "reason": "over_budget"})
                continue
            it["tokens"] = t
            used += t
            kept.append(it)

        # 6) 呈现顺序：第 2 强的挪到最后
        #    模型对长上下文的开头和结尾利用率高，中间最弱。分数降序排的话，
        #    第 2 名刚好落在次优位置；把它挪到末尾，中间的噪音就不会挤掉强证据。
        if len(kept) >= 3:
            kept = [kept[0]] + kept[2:] + [kept[1]]

        # 7) 编号 + 渲染
        blocks: list[str] = []
        sources: list[Source] = []
        for i, it in enumerate(kept, 1):
            head = f"[{i}] 标题：{it['title_path']}" if it["title_path"] else f"[{i}]"
            body = it["text"] + ("\n……（本条因长度截断）" if it["truncated"] else "")
            blocks.append(f"{head}\n{body}")
            sources.append(Source(
                idx=i,
                chunk_id=it["chunk_id"],
                chunk_ids=it["chunk_ids"],
                title_path=it["title_path"],
                url=it["url"],
                score=it["score"],
                tokens=it["tokens"],
                truncated=it["truncated"],
            ))

        # 空材料也要给出合法 prompt：生成层要能走「拒答」而不是拼出半截字符串
        body = "\n\n".join(blocks) if blocks else "（无检索结果）"
        # hist_block 为空串时，这行与加多轮之前逐字节相同
        prompt = f"{self.system}\n\n【材料】\n{body}{hist_block}\n\n【问题】\n{query}"

        return Assembled(
            prompt=prompt,
            sources=sources,
            dropped=dropped,
            tokens_total=count_tokens(prompt),
            tokens_evidence=used,
            budget=self.budget,
            tokens_history=count_tokens(hist_block),
        )
