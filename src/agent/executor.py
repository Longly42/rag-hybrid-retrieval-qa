"""Executor：证据池 + 原问题 -> 带引用的草稿——多 Agent 的第三步。

为什么直接复用 src.generate.answer.generate，而不是另写一套生成 prompt：
    多 Agent 和单 Agent 基线要比的是「规划 + 评审返工」带来的增量，不是
    「谁的 prompt 写得好」。Executor 的 prompt 就是 ContextBuilder.build 产出的
    那一份（system + 【材料】 + 【问题】），generate() 的拒答口径、引用校验也
    原样复用；这样两边唯一的差别只剩多出来的规划和评审环节，对照才公平。

为什么返工要把评审意见追加在 prompt 末尾、而不是替换【问题】：
    替换问题会让引用编号和材料对不上（材料是围绕原问题拼的）；追加在最后
    则是「同一份材料，再读一遍修改意见」，原有 [1]~[n] 编号保持不变，
    校验逻辑不用动。代价是多几百 token，但只在返工轮才发生。

为什么 generate 失败不在这里抛异常：
    和 answer.py 的取舍一致：网络/额度抖动返回带 error 的空 Answer，
    由 Orchestrator 决定重试还是收尾。抛异常会把「抖一下」变成整题崩掉。

用法：由 orchestrator 组装，一般不单独跑。
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Callable

from ..generate.answer import Answer, generate
from ..generate.context import Assembled, ContextBuilder, count_tokens

FEEDBACK_HEADER = (
    "\n\n【评审意见】\n上一轮草稿存在以下问题，请逐条修正后重新作答："
    "仍只依据【材料】，每条结论后用 [序号] 标注来源，材料里没有的内容不要写。\n"
)


def attach_feedback(asm: Assembled, feedback: str | None) -> Assembled:
    """把评审意见拼到 prompt 末尾，返回新的 Assembled（原对象不动）。

    sources / by_index 原样保留：编号没变，引用校验照旧能对上。
    """
    text = (feedback or "").strip()
    if not text:
        return asm
    prompt = asm.prompt + FEEDBACK_HEADER + text
    return replace(asm, prompt=prompt, tokens_total=count_tokens(prompt))


@dataclass
class ExecResult:
    """一次 Executor 调用的产出：拼好的上下文 + 模型答案 + 本轮用的反馈。"""

    assembled: Assembled
    answer: Answer
    feedback: str | None = None


class Executor:
    """封装 ContextBuilder.build + generate，可注入假的 generate_fn 做离线测试。"""

    def __init__(
        self,
        builder: ContextBuilder,
        *,
        generate_fn: Callable[..., Answer] = generate,
        gen_kwargs: dict[str, Any] | None = None,
    ):
        self.builder = builder
        self.generate_fn = generate_fn
        self.gen_kwargs = dict(gen_kwargs or {})

    def run(
        self,
        question: str,
        hits: list[tuple[str, float]],
        *,
        history: list[dict] | None = None,
        feedback: str | None = None,
    ) -> ExecResult:
        """原问题 + 证据 hits（+ 返工意见）-> 草稿。不调模型以外的任何东西。"""
        asm = self.builder.build(question, hits, history=history)
        if feedback:
            asm = attach_feedback(asm, feedback)
        answer = self.generate_fn(asm, **self.gen_kwargs)
        return ExecResult(assembled=asm, answer=answer, feedback=feedback)
