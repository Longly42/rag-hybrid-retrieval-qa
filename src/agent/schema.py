"""多 Agent 协作的数据契约：Plan / Evidence / Critique / RunTrace。

为什么先定契约、再写角色：
    Planner 产出 Plan，Retriever 消费 Plan.queries 产出证据池（Evidence 列表），
    Executor 消费证据池产出草稿，Critic 产出 Critique 决定 pass / rework / refuse。
    四个角色之间如果靠 dict 口头约定，字段名改一次就要全局搜字符串；写成数据类后，
    「谁吃什么、谁吐什么」进了类型签名，轨迹 JSONL 也能直接由 to_dict() 落盘。

边界：
    本模块只放数据结构与序列化，不放任何模型调用 / 检索逻辑 —— 那些属于各角色模块。
    同名的业务常量（MAX_QUERIES 等）留在各自模块，契约层不替它们做决定。
"""

from __future__ import annotations

import json
import secrets
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

# Critic 的三种裁决。用字符串常量而不是 Enum：要原样写进 JSONL，
# 也要从模型输出的 JSON 里直接比对，字符串最省事。
VERDICT_PASS = "pass"
VERDICT_REWORK = "rework"
VERDICT_REFUSE = "refuse"
VERDICTS = (VERDICT_PASS, VERDICT_REWORK, VERDICT_REFUSE)


@dataclass
class Plan:
    """Planner 的输出：一个原问题 -> 若干子问题 + 若干检索式。

    fallback=True 表示模型两次都没给出合法结果，queries 退化成 [原问题]：
    多 Agent 少了规划，但链路不断 —— 效果等价于单 Agent 基线，而不是整题报错。
    """

    question: str
    sub_questions: list[str] = field(default_factory=list)
    queries: list[str] = field(default_factory=list)
    fallback: bool = False
    attempts: int = 1            # LLM 调用次数（含重试），用于统计成本
    error: str | None = None     # 最后一次失败原因，仅 fallback 时有值
    raw: str = ""                # 模型最后一次原始输出（截断），排查坏 JSON 用

    def to_dict(self) -> dict[str, Any]:
        return {
            "question": self.question,
            "sub_questions": list(self.sub_questions),
            "queries": list(self.queries),
            "fallback": self.fallback,
            "attempts": self.attempts,
            "error": self.error,
            "raw": self.raw,
        }


@dataclass
class Evidence:
    """Retriever 的证据池条目：跨查询去重后，一个 chunk 一条。

    score 取该 chunk 在所有查询结果里的最高分，from_query / rank 记这个最高分
    来自哪条检索式、排第几 —— 归因时能分清「原问题召回的」还是「子问题补查的」。
    """

    chunk_id: str
    score: float
    from_query: str
    rank: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "score": self.score,
            "from_query": self.from_query,
            "rank": self.rank,
        }


@dataclass
class Critique:
    """Critic 的裁决。verdict 只允许 pass / rework / refuse 三个值。

    source 记这条裁决是规则层（rule）还是模型层（llm）给的：
    规则层一票 rework 时，LLM 层的意见只作为 issues 参考，不再改变 verdict。
    """

    verdict: str
    issues: list[str] = field(default_factory=list)
    new_queries: list[str] = field(default_factory=list)
    round: int = 1
    source: str = "llm"

    def __post_init__(self) -> None:
        if self.verdict not in VERDICTS:
            raise ValueError(f"verdict 必须是 {VERDICTS} 之一，得到 {self.verdict!r}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "verdict": self.verdict,
            "issues": list(self.issues),
            "new_queries": list(self.new_queries),
            "round": self.round,
            "source": self.source,
        }


def _now() -> str:
    return datetime.now().astimezone().isoformat(timespec="milliseconds")


@dataclass
class RunTrace:
    """一次多 Agent 运行的轨迹：每个角色动作一条事件，按发生顺序追加。

    为什么事件用 dict 而不是给每种角色建一个类：
        轨迹是给人看、给 JSONL 落盘的，字段随 step 演进（step13 加证据字段、
        step14 加 verdict），dict + 公共字段（seq / role / ts）比每加一个字段
        就改一次类省事；契约的刚性留给 Plan / Critique。
    """

    question: str
    run_id: str = ""
    events: list[dict[str, Any]] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.run_id:
            self.run_id = time.strftime("%Y%m%d-%H%M%S") + "-" + secrets.token_hex(3)

    def add(self, role: str, **fields: Any) -> dict[str, Any]:
        """追加一条事件并返回它。公共字段在前，业务字段由调用方传。"""
        event: dict[str, Any] = {"seq": len(self.events) + 1, "role": role, "ts": _now(), **fields}
        self.events.append(event)
        return event

    def write_jsonl(self, path: str | Path) -> Path:
        """事件逐行写 JSONL，返回落盘路径（父目录不存在时自动建）。"""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("w", encoding="utf-8", newline="\n") as f:
            for event in self.events:
                f.write(json.dumps(event, ensure_ascii=False, default=str) + "\n")
        return p
