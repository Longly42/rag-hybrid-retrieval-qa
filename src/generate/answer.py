"""生成 + 引用校验：把拼好的 prompt 送进模型，回来的是带引用的答案。

为什么引用要在这里校验，而不是等展示时再说：
    模型一定会编编号 —— 材料只有 [1]~[4]，它能写出 [7]；也可能引用一个
    跟答案无关的块。如果不校验，引用就是装饰品，溯源链在这一步断掉。
    所以校验放在生成的返回值里，让调用方拿到的是「合法引用 / 非法编号」
    两个明确的列表，而不是一段需要事后解析的文本。

为什么拒答靠字符串约定，不靠模型自报：
    OpenAI 兼容接口拿不到「置信度」这类字段。最可靠的做法是在 system prompt
    里规定一句固定话术（『文档中未涉及』），生成后做子串判断。
    约定越死，评测越稳 —— 换个模型也不用改判断逻辑。

为什么失败不抛异常：
    生成层上游是 CLI 和（以后的）HTTP 接口，抛异常会把「网络抖一下」变成
    整个请求 500。返回带 error 字段的空答案，调用方决定怎么处理。
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field

import requests

from .context import Assembled

# 密钥、端点、模型名的解析只在 rewrite.py 里做一份（那边已经处理了 .env）
from ..retrieval.rewrite import API_KEY, BASE_URL, CHAT_EXTRA, MODEL

MAX_TOKENS = 2000         # 技术问答答案通常 300~600 字；qwen4-max / glm 都会带
                          # 一段思考，推理 token 也吃这个额度，所以留 2000 余量
TEMPERATURE = 0.25        # 不求创意，只求贴着材料说话；0 有时会让模型过度保守
TIMEOUT = 60              # 秒。qwen4-max 实测 2~8s，60 是网络抖动的余量
REFUSAL_MARK = "文档中未涉及"
REFUSAL_HEAD = 60         # 拒答话术必须出现在开头 60 字内才算拒答，理由见下

_CITE = re.compile(r"\[(\d{1,2})\]")


@dataclass
class Answer:
    text: str = ""
    citations: list[int] = field(default_factory=list)   # 合法且去重、保序
    invalid: list[int] = field(default_factory=list)     # 模型编出来的编号
    refused: bool = False
    latency_ms: float = 0.0
    model: str = MODEL
    error: str | None = None
    finish_reason: str | None = None                     # "length" = 被 max_tokens 截断
    assembled: Assembled | None = None                   # 留着做溯源：编号 -> chunk_id -> url

    @property
    def chunk_ids(self) -> list[str]:
        """答案实际引用了哪些 chunk。没有 assembled 就返回空，调用方自己判空。"""
        if self.assembled is None:
            return []
        m = self.assembled.by_index
        return [m[i] for i in self.citations if i in m]

    def urls(self) -> list[str]:
        if self.assembled is None:
            return []
        by_idx = {s.idx: s.url for s in self.assembled.sources}
        return [by_idx[i] for i in self.citations if i in by_idx and by_idx[i]]


def parse_citations(text: str, valid_idx: set[int]) -> tuple[list[int], list[int]]:
    """从答案里抽 [n]，返回（合法引用, 非法编号），两边都去重保序。

    为什么要去重：模型经常在同一个结论后写两次 [2][2]，或者段末再总结一遍。
    重复计数会让「引用命中率」这类指标虚高。
    """
    cites: list[int] = []
    invalid: list[int] = []
    for m in _CITE.finditer(text):
        i = int(m.group(1))
        bucket = cites if i in valid_idx else invalid
        if i not in bucket:
            bucket.append(i)
    return cites, invalid


def generate(asm: Assembled, model: str = MODEL, temperature: float = TEMPERATURE,
             max_tokens: int = MAX_TOKENS, timeout: int = TIMEOUT) -> Answer:
    """一条 Assembled -> 一条 Answer。空材料时直接拒答，不浪费一次调用。"""
    if not asm.sources:
        return Answer(text=REFUSAL_MARK, refused=True, model=model,
                      error="no_context", assembled=asm)

    t0 = time.perf_counter()
    try:
        resp = requests.post(
            f"{BASE_URL.rstrip('/')}/chat/completions",
            headers={"Authorization": f"Bearer {API_KEY}"},
            json={
                "model": model,
                "messages": [{"role": "user", "content": asm.prompt}],
                "temperature": temperature,
                "max_tokens": max_tokens,
                **CHAT_EXTRA,
            },
            timeout=timeout,
        )
        resp.raise_for_status()
        choice = resp.json()["choices"][0]
        text = (choice["message"]["content"] or "").strip()
        finish = choice.get("finish_reason")
        reasoning = choice["message"].get("reasoning_content") or ""
    except Exception as e:                      # 网络 / 额度 / 结构异常：降级不抛
        return Answer(latency_ms=(time.perf_counter() - t0) * 1000, model=model,
                      error=f"{type(e).__name__}: {e}", assembled=asm)

    if not text:
        # 带思考链的模型专用坑：max_tokens 被 reasoning 吃满时 content 是空字符串。
        # 不单独判的话会得到一个「0 引用、不拒答」的静默空答案，指标里看不出来。
        return Answer(latency_ms=(time.perf_counter() - t0) * 1000, model=model,
                      error=f"空答案：finish={finish}，思考 {len(reasoning)} 字"
                            f"（max_tokens={max_tokens}）",
                      finish_reason=finish, assembled=asm)

    cites, invalid = parse_citations(text, set(asm.by_index))
    return Answer(
        text=text,
        citations=cites,
        invalid=invalid,
        # 判定口径（2026-12-04 改）：话术出现在开头即算拒答，不再要求零引用。
        # 原来的「有引用就不算拒答」在负样本上会误判 —— 模型答的是
        # 「文档中未涉及。材料仅包含 Vue 异步组件 [1][2]…没有 Go 的 context 内容」，
        # 这既拒了答又说明了为什么拒，比光秃秃一句「未涉及」对用户更有用，
        # 却因为引用了材料被判成硬答（12 条里 7 条全中这个坑）。
        # 加「开头 60 字」的位置约束，是为了堵住反例：先正经答一大段，
        # 末尾再补一句「文档中未涉及」来骗过判定。
        refused=(REFUSAL_MARK in text[:REFUSAL_HEAD]),
        latency_ms=(time.perf_counter() - t0) * 1000,
        model=model,
        finish_reason=finish,
        assembled=asm,
    )
