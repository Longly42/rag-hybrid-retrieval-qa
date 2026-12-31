"""Critic：评审草稿该 pass / 返工 / 拒答——多 Agent 的第四步。

为什么分「规则层 + 模型层」两层，而不是全交给模型：
    1. 非法引用（材料只有 [1]~[5]，草稿写 [9]）是硬错误，没有讨论空间。
       模型评审偶尔会「看着差不多就 pass」，但编造编号一次都不能放过，
       所以规则层一票 rework，模型层的意见只作为 issues 参考、不改变裁决。
    2. 反过来，只靠规则也判不了「子问题答全了没有、结论和证据对不对得上」，
       这部分才需要模型读材料做判断。
    3. 模型评审自己也可能失败（网络 / 额度 / 坏 JSON）。这时规则层没问题的
       按 pass 放行（source=fallback），规则层有问题的按 rework —— 绝不因为
       评审挂了就把好答案卡死，也绝不放过非法引用。

为什么规则层先看「没材料」再谈其他：
    证据池为空时 generate 根本不会调模型，直接返回 REFUSAL_MARK。这是正确行为，
    评审也不需要再花一次调用去确认「确实没材料」。

为什么评审失败重试 1 次后不再重试：
    和 Planner 同一个理由：一次评审抽风就重试到死，单题延迟会失控；
    max_rounds 是硬上限，评审层的失败用 fallback 降级更可控。

模型层输出契约（严格 JSON）：
    {"verdict": "pass|rework|refuse", "issues": ["具体问题"], "new_queries": ["补检索式"]}
    - rework 且给了 new_queries → Orchestrator 回 Retriever 补查；
    - rework 没给 new_queries → 带着 issues 重走 Executor；
    - refuse → 终稿用 REFUSAL_MARK 拒答。
    new_queries 会过滤掉已经检索过的 query（重复搜不会带来新证据）。

用法：由 orchestrator 组装，一般不单独跑。
"""

from __future__ import annotations

import json
import re
from typing import Callable

import requests

from ..generate.answer import Answer
from ..generate.context import Assembled
from ..retrieval.rewrite import API_KEY, BASE_URL, CHAT_EXTRA, MODEL
from .schema import (
    VERDICT_PASS,
    VERDICT_REFUSE,
    VERDICT_REWORK,
    VERDICTS,
    Critique,
    Plan,
)

CRITIC_TEMPERATURE = 0.0     # 评审要稳定，同一份草稿尽量给同一个裁决
CRITIC_MAX_TOKENS = 1200     # 带思考链，正文只要一小段 JSON
CRITIC_TIMEOUT = 60
MAX_ISSUES = 6
MAX_NEW_QUERIES = 3          # 补查太多会把一轮的检索延迟拉爆；3 条够覆盖漏掉的子问题
EVIDENCE_CLIP_CHARS = 280    # 每条证据给评审看的正文长度；评审判「有没有覆盖」，不需要全文
DRAFT_CLIP_CHARS = 1200
_RAW_LIMIT = 400
_MAX_ATTEMPTS = 2

_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


class CriticError(RuntimeError):
    """评审的模型调用失败（未配置 key / 网络 / 空答案）。"""


def _as_str_list(value) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, list):
        return []
    return [item.strip() for item in value if isinstance(item, str) and item.strip()]


def _dedupe(items: list[str]) -> list[str]:
    out: list[str] = []
    for item in items:
        if item not in out:
            out.append(item)
    return out


def _evidence_text(asm: Assembled, store) -> str:
    """把源材料压成评审能读的清单：[序号] 标题 + 正文摘要。

    Source 里只有元数据、没有正文；正文要回 ChunkStore 按 chunk_id 取
    （合并成节的块按 chunk_ids 依次取）。store 没传时退化成只给标题。
    """
    lines: list[str] = []
    for s in asm.sources:
        body = ""
        if store is not None:
            parts: list[str] = []
            for cid in s.chunk_ids or [s.chunk_id]:
                meta = store.get(cid)
                if meta is not None and meta.text:
                    parts.append(meta.text)
            body = "\n".join(parts).strip()
        if len(body) > EVIDENCE_CLIP_CHARS:
            body = body[:EVIDENCE_CLIP_CHARS] + "……"
        title = s.title_path or "(无标题)"
        lines.append(f"[{s.idx}] {title}" + (f"\n{body}" if body else ""))
    return "\n\n".join(lines) if lines else "（无材料）"


def build_prompt(
    question: str,
    draft: Answer,
    asm: Assembled,
    *,
    plan: Plan | None = None,
    searched: list[str] | None = None,
    store=None,
) -> str:
    subs = "\n".join(f"- {x}" for x in (plan.sub_questions if plan else [])) or "（无）"
    searched_text = "；".join(searched or []) or "（无）"
    draft_text = (draft.text or "").strip() or "（空）"
    if len(draft_text) > DRAFT_CLIP_CHARS:
        draft_text = draft_text[:DRAFT_CLIP_CHARS] + "……"
    refusal_note = "（模型自报拒答）" if draft.refused else ""
    return f"""你是评审（Critic）。检查一份草稿答案是否严格依据【材料】、是否覆盖【问题】和子问题。

【问题】{question}
【子问题】
{subs}

【材料】
{_evidence_text(asm, store)}

【草稿】{refusal_note}
{draft_text}

【已检索过的查询（new_queries 不要重复）】{searched_text}

判定口径：
- pass：子问题都能从材料找到依据，草稿结论都标了正确的 [序号]，没有编造材料里没有的内容。
- rework：有子问题没答到 / 引用与结论对不上 / 该引没引 / 答非所问。issues 写具体问题；
  若缺的是证据，给 1~{MAX_NEW_QUERIES} 条换角度或更具体的 new_queries（术语、配置项名、报错关键词），
  不要重复已检索过的查询；若证据已够、只是草稿写得不对，new_queries 留空数组。
- refuse：材料与问题无关、文档确实没有答案时用。

只输出一个 JSON 对象，不要解释、不要 Markdown 代码块。格式：
{{"verdict": "pass|rework|refuse", "issues": ["具体问题"], "new_queries": ["补检索式"]}}"""


def parse_critique(text: str) -> tuple[str, list[str], list[str]]:
    """解析评审输出，返回 (verdict, issues, new_queries)；不合规抛 ValueError。"""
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

    verdict = str(data.get("verdict", "")).strip().lower()
    if verdict not in VERDICTS:
        raise ValueError(f"verdict 必须是 {VERDICTS} 之一，得到 {verdict!r}")

    issues = _dedupe(_as_str_list(data.get("issues")))[:MAX_ISSUES]
    new_queries = _dedupe(_as_str_list(data.get("new_queries")))
    return verdict, issues, new_queries


def _call_llm(
    prompt: str,
    *,
    model: str = MODEL,
    temperature: float = CRITIC_TEMPERATURE,
    max_tokens: int = CRITIC_MAX_TOKENS,
    timeout: int = CRITIC_TIMEOUT,
) -> str:
    if not API_KEY:
        raise CriticError("未配置 LLM_API_KEY")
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
    except CriticError:
        raise
    except Exception as exc:
        raise CriticError(f"{type(exc).__name__}: {exc}") from exc
    if not content:
        raise CriticError(f"空答案：finish={finish}（max_tokens={max_tokens}）")
    return content


class Critic:
    def __init__(
        self,
        *,
        store=None,
        call: Callable[[str], str] | None = None,
    ):
        self.store = store
        self.call = call or _call_llm
        self.last_attempts = 0      # 上一次 review 实际调了几次模型（0/1/2）
        self.last_raw = ""          # 上一次原始输出，排查看

    def _rule_issues(self, draft: Answer, asm: Assembled) -> list[str]:
        issues: list[str] = []
        if draft.invalid:
            invalid = sorted(set(int(i) for i in draft.invalid))
            issues.append(
                f"草稿引用了材料里不存在的编号 {invalid}（材料只有 1~{len(asm.sources)}）"
            )
        if draft.error and not draft.refused:
            issues.append(f"上一轮生成失败：{draft.error}")
        return issues

    def review(
        self,
        question: str,
        draft: Answer,
        asm: Assembled,
        *,
        plan: Plan | None = None,
        round: int = 1,
        searched: list[str] | None = None,
    ) -> Critique:
        self.last_attempts = 0
        self.last_raw = ""
        if not asm.sources:
            # 证据池为空：generate 没有调模型，直接拒答是对的，不必再问评审
            return Critique(
                verdict=VERDICT_REFUSE,
                issues=["证据池为空：没有可依据的材料"],
                round=round,
                source="rule",
            )

        rule = self._rule_issues(draft, asm)
        prompt = build_prompt(
            question, draft, asm, plan=plan, searched=searched, store=self.store
        )

        verdict = ""
        issues: list[str] = []
        new_queries: list[str] = []
        last_error = ""
        for _ in range(_MAX_ATTEMPTS):
            self.last_attempts += 1
            try:
                raw = self.call(prompt)
                self.last_raw = raw[:_RAW_LIMIT]
                verdict, issues, new_queries = parse_critique(raw)
                last_error = ""
                break
            except Exception as exc:  # CriticError / ValueError / 注入的假函数异常
                last_error = f"{type(exc).__name__}: {exc}"
                verdict = ""

        searched_set = set(searched or [])
        new_queries = [q for q in _dedupe(new_queries) if q not in searched_set][:MAX_NEW_QUERIES]

        if not verdict:
            # 评审模型两次都没给出合法裁决：规则层有错照判 rework，没错按 pass 放行
            if rule:
                return Critique(
                    verdict=VERDICT_REWORK,
                    issues=rule + [f"评审调用失败，仅按规则层裁决：{last_error}"],
                    round=round,
                    source="rule",
                )
            return Critique(
                verdict=VERDICT_PASS,
                issues=[f"评审调用失败，规则层无问题按通过处理：{last_error}"],
                round=round,
                source="fallback",
            )

        if rule:
            # 规则层一票 rework：模型层的 verdict 不采纳，只收它的 issues 和补查建议
            merged = _dedupe(rule + issues)[:MAX_ISSUES]
            return Critique(
                verdict=VERDICT_REWORK,
                issues=merged,
                new_queries=new_queries,
                round=round,
                source="rule",
            )

        if verdict != VERDICT_REWORK:
            new_queries = []        # pass / refuse 时补查建议没有意义，不往下传
        return Critique(
            verdict=verdict,
            issues=issues,
            new_queries=new_queries,
            round=round,
            source="llm",
        )
