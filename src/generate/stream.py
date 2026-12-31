"""流式生成：把「等 8 秒看答案」变成「0.9 秒就有反应」。

为什么新增一条路径，而不是把 generate() 改成流式：
    generate() 是评测的唯一口径 —— eval_gen.py 那 120 题基线全依赖它。
    改它等于同时改评测：引用校验的时机、拒答判定、finish_reason 的收集，
    任何一处漂移，12-04 那组 0.6759 / 0.7778 就失去可比性。
    所以流式是**并列的第二条路**：复用 parse_citations / 拒答话术 / Answer
    结构，但一个走整包 POST，一个走 iter_lines 增量。
    想知道流式有没有写歪，就看 done 事件里的数字和 eval_gen 的逐题明细
    对不对得上 —— 两条路口径一致的话，同一道题应该给出同样的引用和拒答判定。

为什么第一个事件是 sources，而不是先流正文：
    检索 0.8s 就结束了，而首正文要等到 3.6s（思考链先流 1200 字）。
    这中间两秒多如果什么都不发，前端就是一个白屏。
    先把「找到了这几条材料」推出去，等待才有内容支撑，而不是盯一个转圈。
    这也是把这 0.8s 的成果变现，不是攒到最后一次性给。

为什么引用校验只能放在最后一个事件里：
    [3] 可能出现在正文的任何位置，包括最后一句。
    边流边校验会把「后面才出现的合法编号」误判成编造 —— 那会误伤。
    所以流式期间只累积文本，结束时一次性 parse，和 generate() 调同一个函数。

为什么事件里同时带 event: 和 kind 字段：
    EventSource 用 addEventListener("delta", ...) 靠 event: 分流；
    用 fetch + getReader 手动解析的人只想 JSON.parse 后 switch kind。
    两种消费方式都别让人再猜一次，冗余几十字节换掉一个坑。

服务层还欠一件事（本模块刻意不做）：
    心跳。检索那 0.8s 里一个字节都没有，中间挡了代理的话连接会被判死。
    但心跳的间隔属于 HTTP 层的考量，塞进生成器会让它和 SSE 传输耦在一起。
"""

from __future__ import annotations

import json
import time
from collections.abc import Iterator
from dataclasses import dataclass

import requests

from .answer import (MAX_TOKENS, REFUSAL_HEAD, REFUSAL_MARK, TEMPERATURE,
                     TIMEOUT, Answer, parse_citations)
from .context import Assembled

# 密钥、端点、模型名的解析只在 rewrite.py 里做一份（那边已经处理了 .env）
from ..retrieval.rewrite import API_KEY, BASE_URL, CHAT_EXTRA, MODEL

# 思考流按字数攒批，不逐字发。
# 1200 字的思考大约是几百个 delta，逐个推给前端就是几百次 DOM 更新，
# 浏览器会抖，网络上是几百个几十字节的事件也浪费。攒到 40 字一批，
# 事件数掉一个数量级，肉眼看还是连续的。
THINK_BATCH_CHARS = 40


@dataclass(frozen=True)
class Event:
    """一条 SSE 事件。kind 决定类型，data 是任意可 JSON 化的负载。"""

    kind: str
    data: dict

    def sse(self) -> str:
        """渲染成 wire 格式。

        事件之间必须空行分隔，这是 SSE 的硬要求 —— 少一个空行，
        浏览器会把两条事件粘成一条，表现为「前端收到的 JSON 解析失败」，
        而且报错位置完全指不到这里。
        """
        payload = json.dumps({"kind": self.kind, **self.data}, ensure_ascii=False)
        return f"event: {self.kind}\ndata: {payload}\n\n"

    def as_dict(self) -> dict:
        """给不走 HTTP 的调用方（CLI、测试）用，省一次 json 往返。"""
        return {"kind": self.kind, **self.data}


def stream_answer(
    asm: Assembled,
    *,
    model: str = MODEL,
    temperature: float = TEMPERATURE,
    max_tokens: int = MAX_TOKENS,
    timeout: int = TIMEOUT,
    emit_thinking: bool = True,
) -> Iterator[Event]:
    """一条 Assembled -> 一串 Event。顺序固定：sources → thinking* → delta* → done。

    异常一律不抛，都折成 error 事件：上游是 HTTP 接口，抛出去就是 500，
    而前端已经渲染了一半，500 只会让它连「哪一步断了」都不知道。
    """
    t0 = time.perf_counter()

    def ms() -> float:
        return round((time.perf_counter() - t0) * 1000, 1)

    # ---- 0) 空材料：和 generate() 同口径，直接拒答，不花一次调用 ----
    if not asm.sources:
        yield Event("done", {
            "text": REFUSAL_MARK,
            "citations": [], "invalid": [],
            "refused": True,
            "finish_reason": None,
            "truncated": False,
            "error": "no_context",
            "sources": [],
            "chunk_ids": [],
            "thinking_chars": 0,
            "first_token_ms": None,
            "first_content_ms": None,
            "gen_ms": 0.0,
            "total_ms": ms(),
            "model": model,
            "interrupted": None,
        })
        return

    # ---- 1) 先交底：材料有哪些 ----
    yield Event("sources", {
        "items": [
            {"idx": s.idx, "title": s.title_path, "url": s.url,
             "tokens": s.tokens, "truncated": s.truncated}
            for s in asm.sources
        ],
        "prompt_tokens": asm.tokens_total,
        "t_ms": ms(),
    })

    # ---- 2) 建连 ----
    try:
        resp = requests.post(
            f"{BASE_URL.rstrip('/')}/chat/completions",
            headers={"Authorization": f"Bearer {API_KEY}"},
            json={
                "model": model,
                "messages": [{"role": "user", "content": asm.prompt}],
                "temperature": temperature,
                "max_tokens": max_tokens,
                "stream": True,
                **CHAT_EXTRA,
            },
            timeout=timeout,
            stream=True,
        )
        resp.raise_for_status()
    except Exception as e:                      # 网络 / 额度 / 鉴权：连不上就没内容
        yield Event("error", {
            "stage": "connect",
            "message": f"{type(e).__name__}: {e}",
            "partial": "",
            "interrupted": None,
            "thinking_chars": 0,
            "finish_reason": None,
            "t_ms": ms(),
        })
        return

    # ---- 3) 读流 ----
    parts: list[str] = []          # 正文增量
    pending: list[str] = []        # 待发的思考增量
    pending_len = 0
    n_reason = 0
    finish: str | None = None
    first_token_ms: float | None = None
    first_content_ms: float | None = None
    interrupted: str | None = None

    try:
        for raw in resp.iter_lines():
            if not raw:
                continue
            # 不用 resp.decode_unicode：DashScope 不回 charset 时 requests 会
            # 退回 ISO-8859-1，中文直接变乱码。自己 utf-8 解码最稳。
            line = raw.decode("utf-8", errors="replace").strip()
            if line.startswith("data:"):
                line = line[5:].strip()
            if not line:
                continue
            if line == "[DONE]":
                break
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue        # 实现里可能夹注释行，单行坏了不该让整条流崩掉

            choices = obj.get("choices") or []
            if not choices:
                continue
            ch = choices[0]
            delta = ch.get("delta") or {}

            rc = delta.get("reasoning_content") or ""
            if rc:
                n_reason += len(rc)
                if first_token_ms is None:
                    first_token_ms = ms()
                if emit_thinking:
                    pending.append(rc)
                    pending_len += len(rc)
                    if pending_len >= THINK_BATCH_CHARS:
                        yield Event("thinking", {
                            "delta": "".join(pending), "t_ms": ms(),
                        })
                        pending, pending_len = [], 0

            cc = delta.get("content") or ""
            if cc:
                if first_content_ms is None:
                    first_content_ms = ms()
                parts.append(cc)
                # 正文不攒批：打字机的颗粒度就是模型给 delta 的颗粒度，
                # 再合并会让输出变成一段一段蹦，反而不像在写。
                yield Event("delta", {"text": cc, "t_ms": ms()})

            if ch.get("finish_reason"):
                finish = ch["finish_reason"]
    except Exception as e:
        # 中途断流：已经收到的正文要保住，不能因为尾巴断了就当没发生过
        interrupted = f"{type(e).__name__}: {e}"
    finally:
        try:
            resp.close()
        except Exception:
            pass

    # 思考尾巴没攒够一批也要发出去，否则前端停在一半不动
    if emit_thinking and pending:
        yield Event("thinking", {"delta": "".join(pending), "t_ms": ms()})

    # ---- 4) 收尾 ----
    text = "".join(parts).strip()
    gen_ms = ms()

    # 空答案 + finish=length = 思考链把 max_tokens 吃满了（q010/q049/q101 就是这病）。
    # 不单独判的话，前端会收到「连上了、sources 有了、然后一个字没有」，
    # 这种半死状态最难查 —— 它看起来像前端渲染 bug，其实是上游 token 用尽。
    if not text:
        why = (f"思考 {n_reason} 字吃满了 max_tokens={max_tokens}"
               if finish == "length" else f"finish={finish}")
        yield Event("error", {
            "stage": "empty",
            "message": f"空答案：{why}",
            "partial": "",
            "interrupted": interrupted,
            "thinking_chars": n_reason,
            "finish_reason": finish,
            "t_ms": gen_ms,
        })
        return

    # 引用与拒答口径完全照搬 generate()，一个字都不改
    cites, invalid = parse_citations(text, set(asm.by_index))
    ans = Answer(
        text=text,
        citations=cites,
        invalid=invalid,
        refused=(REFUSAL_MARK in text[:REFUSAL_HEAD]),
        latency_ms=gen_ms,
        model=model,
        error=interrupted,
        finish_reason=finish,
        assembled=asm,
    )

    yield Event("done", {
        "text": ans.text,
        "citations": ans.citations,
        "invalid": ans.invalid,
        "refused": ans.refused,
        "finish_reason": ans.finish_reason,
        "truncated": ans.finish_reason == "length",   # 有正文但被截断，前端要提示
        "error": interrupted,       # 断流时这里非空，但 text 仍然有效
        "sources": [
            {"idx": s.idx, "title": s.title_path, "url": s.url,
             "chunk_ids": s.chunk_ids}
            for s in asm.sources
        ],
        "chunk_ids": ans.chunk_ids,
        "thinking_chars": n_reason,
        "first_token_ms": first_token_ms,
        "first_content_ms": first_content_ms,
        "gen_ms": gen_ms,
        "total_ms": ms(),
        "model": ans.model,
        "interrupted": interrupted,
    })
