"""Planner：把用户问题拆成「子问题 + 检索式」——多 Agent 的第一步。

为什么拆成子问题和检索式两份：
    子问题是给人看、给 Executor / Critic 对账的（「两个默认值分别是什么」对应两条
    子问题，答完一条漏一条一眼能看出来）；检索式是给 Retriever 直接搜的（关键词化、
    去掉口语）。一份东西同时当两种用途，要么搜不准，要么对不了账。

为什么要求严格 JSON：
    Retriever 要拿到一个确定的 queries 列表。让模型写自然语言计划，后面每一步都得
    再解析一次自由文本，解析失败率会逐层放大。JSON 把 schema 定死，解析失败重试
    一次，最坏情况还有兜底。

为什么 queries 第一条固定是原问题：
    单 Agent 基线就是拿原问题检索的。把原问题钉在第一位，多 Agent 最差也不至于
    比基线少一路召回；子问题检索是在此之上的增量，对照实验才公平。
    （模型自己没遵守时由 parse_plan 拉回来，不靠 prompt 自觉。）

为什么失败重试一次后兜底、而不是抛异常：
    120 题评测要跑几十分钟，其中一题 Planner 抽风就中断整批，代价远大于这一题
    退化成单路检索。fallback=True 会写进 Plan 和轨迹，归因时看得见；
    单独的 CLI 遇到 fallback 返回非 0 退出码，方便脚本发现。

用法（项目根目录，venv 解释器）：
    python -m src.agent.planner "Django 的 SESSION_COOKIE_AGE 和 CSRF_COOKIE_AGE 默认值分别是多少？"
    python -m src.agent.planner "..." --json --show-raw
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from typing import Callable

import requests

from ..retrieval.rewrite import API_KEY, BASE_URL, CHAT_EXTRA, MODEL
from .schema import Plan

MAX_QUERIES = 4              # 每条检索式都是一次完整检索（含重排），再多成本压不住
MAX_SUB_QUESTIONS = 4
PLANNER_TEMPERATURE = 0.2    # 只求稳定拆题，不求创意
PLANNER_MAX_TOKENS = 1600    # qwen4-max 带思考链，额度给宽一点；正文只要一小段 JSON
PLANNER_TIMEOUT = 60         # 与 answer.py 一致
HISTORY_MAX_MSGS = 4         # 最近 2 轮，和 context.py 的多轮口径一致
HISTORY_ANSWER_CHARS = 200
RAW_LIMIT = 400              # 轨迹里保留的原始输出上限
_MAX_ATTEMPTS = 2            # 首次 + 重试 1 次

_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


class PlannerError(RuntimeError):
    """Planner 的 LLM 调用失败（未配置 key / 网络 / 空答案）。"""


_PROMPT = """你是检索规划器（Planner）。把用户的技术问题拆成子问题和检索式，供下游检索器使用。

要求：
1. sub_questions：把原问题拆成 1~{max_sub} 个可独立检索的子问题（单跳题就 1 个）；不要回答问题本身。
2. queries：给出 1~{max_q} 条用于检索的查询。第一条必须是用户原问题原文（不做任何改写）；其余每条对应一个子问题，或换一种文档里会出现的说法（术语、函数名/配置项名、报错关键词）。
3. 问题涉及多个实体 / 配置项 / 概念时逐个拆开；问题在语料里可能没有答案时也照常给出检索式，不要提前拒答。
4. 只输出一个 JSON 对象，不要解释、不要 Markdown 代码块。格式：
{{"sub_questions": ["子问题1", "子问题2"], "queries": ["原问题原文", "检索式1", "检索式2"]}}

{history}用户问题：{question}"""


def _history_block(history: list[dict] | None) -> str:
    """把最近几轮压成一段【前文】，空历史返回空串（单轮路径的 prompt 不变）。

    只用来消解「它」「那怎么配」这类指代：Planner 拿不到历史，就会把
    「那怎么配」当成一个独立问题去拆，拆出来的检索式全是无主语的空话。
    """
    if not history:
        return ""
    lines: list[str] = []
    for msg in history[-HISTORY_MAX_MSGS:]:
        text = (msg.get("content") or "").strip()
        if not text:
            continue
        if msg.get("role") == "user":
            lines.append(f"问：{text}")
        elif msg.get("role") == "assistant":
            if len(text) > HISTORY_ANSWER_CHARS:
                text = text[:HISTORY_ANSWER_CHARS] + "……"
            lines.append(f"答：{text}")
    if not lines:
        return ""
    return "【前文】\n" + "\n".join(lines) + "\n\n"


def build_prompt(question: str, history: list[dict] | None = None) -> str:
    return _PROMPT.format(
        max_q=MAX_QUERIES,
        max_sub=MAX_SUB_QUESTIONS,
        history=_history_block(history),
        question=question,
    )


def _as_str_list(value) -> list[str]:
    """把模型给的列表字段洗成 list[str]：单个字符串包成列表，非字符串项丢掉。"""
    if value is None:
        return []
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, list):
        return []
    return [item.strip() for item in value if isinstance(item, str) and item.strip()]


def _dedupe(items: list[str]) -> list[str]:
    """去重保序。模型经常把同一条检索式换个大小写/标点再写一遍，重复检索纯浪费。"""
    out: list[str] = []
    for item in items:
        if item not in out:
            out.append(item)
    return out


def parse_plan(text: str, question: str) -> Plan:
    """把模型输出解析成 Plan；任何不合规都抛 ValueError（由调用方决定重试还是兜底）。

    容错只做两件不改变语义的事：剥 ```json 围栏、从前后废话里截出第一个 {...}。
    字段缺失 / 类型不对 / queries 为空一律算失败 —— 这里放水，后面每一步都得替它兜。
    """
    raw = (text or "").strip()
    if not raw:
        raise ValueError("模型输出为空")
    candidate = _FENCE.sub("", raw).strip()
    try:
        data = json.loads(candidate)
    except json.JSONDecodeError:
        i, j = candidate.find("{"), candidate.rfind("}")
        if i < 0 or j <= i:
            raise ValueError(f"找不到 JSON 对象：{raw[:80]!r}")
        try:
            data = json.loads(candidate[i:j + 1])
        except json.JSONDecodeError as exc:
            raise ValueError(f"JSON 解析失败：{exc}") from exc

    if not isinstance(data, dict):
        raise ValueError(f"顶层必须是 JSON 对象，得到 {type(data).__name__}")

    queries = _dedupe(_as_str_list(data.get("queries")))
    if not queries or "queries" not in data:
        raise ValueError("queries 缺失、为空或不是字符串列表")

    q = question.strip()
    # 原问题钉在第一位：模型没照做（第一条是改写、或干脆没带原问题）也拉回来。
    if queries[0] != q:
        queries = _dedupe([q] + [item for item in queries if item != q])
    subs = _dedupe(_as_str_list(data.get("sub_questions")))

    return Plan(
        question=q,
        sub_questions=subs[:MAX_SUB_QUESTIONS],
        queries=queries[:MAX_QUERIES],
    )


def _call_llm(
    prompt: str,
    *,
    model: str = MODEL,
    temperature: float = PLANNER_TEMPERATURE,
    max_tokens: int = PLANNER_MAX_TOKENS,
    timeout: int = PLANNER_TIMEOUT,
) -> str:
    """一次 chat 调用，返回正文。空正文单独判错 —— 带思考链的模型会把 max_tokens 吃光。"""
    if not API_KEY:
        raise PlannerError("未配置 LLM_API_KEY")
    try:
        resp = requests.post(
            f"{BASE_URL.rstrip('/')}/chat/completions",
            headers={"Authorization": f"Bearer {API_KEY}"},
            json={
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": temperature,
                "max_tokens": max_tokens,
                **CHAT_EXTRA,
            },
            timeout=timeout,
        )
        resp.raise_for_status()
        choice = resp.json()["choices"][0]
        content = (choice["message"].get("content") or "").strip()
        finish = choice.get("finish_reason")
    except PlannerError:
        raise
    except Exception as exc:  # 网络 / 额度 / 结构异常统一转成 PlannerError，由上层兜底
        raise PlannerError(f"{type(exc).__name__}: {exc}") from exc
    if not content:
        raise PlannerError(f"空答案：finish={finish}（max_tokens={max_tokens}）")
    return content


def make_plan(
    question: str,
    history: list[dict] | None = None,
    *,
    call: Callable[[str], str] | None = None,
) -> Plan:
    """问题 -> Plan。最多调 2 次模型（首次 + 重试 1 次），仍失败走兜底。

    call 可注入：冒烟 / 单测时传一个假函数就能验证坏 JSON 的兜底路径，不花 token。
    """
    q = (question or "").strip()
    if not q:
        raise ValueError("question 不能为空")
    prompt = build_prompt(q, history)
    llm = call or _call_llm
    last_error = ""
    raw = ""
    for attempt in range(1, _MAX_ATTEMPTS + 1):
        try:
            raw = llm(prompt)
            plan = parse_plan(raw, q)
            plan.attempts = attempt
            plan.raw = raw[:RAW_LIMIT]
            return plan
        except Exception as exc:  # PlannerError / ValueError / 注入的假函数异常
            last_error = f"{type(exc).__name__}: {exc}"
    return Plan(
        question=q,
        sub_questions=[],
        queries=[q],
        fallback=True,
        attempts=_MAX_ATTEMPTS,
        error=last_error,
        raw=raw[:RAW_LIMIT],
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m src.agent.planner", description="Planner：问题 -> 子问题 + 检索式")
    parser.add_argument("question", help="用户问题")
    parser.add_argument("--json", action="store_true", help="只输出 Plan 的 JSON")
    parser.add_argument("--show-raw", action="store_true", help="附带模型最后一次原始输出")
    args = parser.parse_args(argv)

    try:
        plan = make_plan(args.question)
    except ValueError as exc:
        print(f"[error] {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(plan.to_dict(), ensure_ascii=False, indent=2))
    else:
        print(f"问题：{plan.question}")
        print(f"子问题（{len(plan.sub_questions)}）：")
        for i, item in enumerate(plan.sub_questions, 1):
            print(f"  {i}. {item}")
        print(f"检索式（{len(plan.queries)}）：")
        for i, item in enumerate(plan.queries, 1):
            print(f"  {i}. {item}")
        if plan.fallback:
            print(f"[fallback] 模型输出不合规，已退化为单路检索；原因：{plan.error}")
        if args.show_raw:
            print(f"原始输出：{plan.raw}")
    return 2 if plan.fallback else 0


if __name__ == "__main__":
    raise SystemExit(main())
