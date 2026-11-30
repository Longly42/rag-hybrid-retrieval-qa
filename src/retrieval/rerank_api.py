"""API 版重排：把「决赛评委」从本地 cross-encoder 换成百炼的 text-rerank。

为什么加这个文件，而不是改 rerank.py：
    两者对外签名完全一致（search(query, k)），但成本模型完全不同 ——
    本地模型烧 GPU、要下权重、fp16 调优；API 版零显存、按 token 计费、
    延迟由网络决定。放在两个文件里，A/B 时只换一个类名，管道其余部分不动。

为什么值得试：
    本地 bge-reranker-base 是 base 尺寸的小模型，实测分数全挤在 0.99 以上
    （q004 的 Top-5 是 0.997/0.997/0.996/0.993/0.993），同话题不同小节分不开。
    百炼的 text-rerank 在同样 50 条候选上给出 0.69 / 0.40 / 0.39 / 0.38 这种
    层次分明的分布 —— 如果指标跟着涨，说明瓶颈真是「判据太粗」而不是别的。

降级策略与 rewrite.py 一致：
    没 key、超时、限流、返回结构不对 —— 一律退回初筛顺序，不抛异常。
    重排是决赛评委，评委缺席时按预赛名次录取，总好过整场停摆。
"""

from __future__ import annotations

import os
from pathlib import Path

import requests

# 密钥与 .env 的解析只在 rewrite.py 里做一份：两处各写一遍，
# 迟早出现「改写读到了 key、重排没读到」这种幽灵问题。
from .rewrite import API_KEY

ROOT = Path(__file__).resolve().parents[2]

# 百炼的原生接口，不走 OpenAI 兼容层（兼容层没有 rerank 这个端点）
RERANK_URL = os.environ.get(
    "RERANK_URL",
    "https://dashscope.aliyuncs.com/api/v1/services/rerank/text-rerank/text-rerank",
)
RERANK_MODEL = os.environ.get("RERANK_MODEL", "qwen3.7-text-rerank")
TIMEOUT = 30          # 秒。50 条候选实测 0.6s，30s 是留给网络抖动的余量
MAX_DOCS = 50         # 单次请求的候选上限，与本地重排的 depth 对齐


class ApiReranker:
    """包装一个初筛检索器，对外仍是 search(query, k) —— 和 Reranker 可互换。"""

    def __init__(self, base, texts: dict[str, str], depth: int = 50,
                 model: str = RERANK_MODEL, url: str = RERANK_URL,
                 timeout: int = TIMEOUT):
        self.base = base
        self.texts = texts
        self.depth = depth
        self.model = model
        self.url = url
        self.timeout = timeout
        self.failures = 0        # 降级次数，评测结束时看一眼就知道 API 稳不稳

    def search(self, query: str, k: int = 5) -> list[tuple[str, float]]:
        d = max(k, self.depth)       # 同本地重排：池子不能比 k 还小
        cand = self.base.search(query, min(d, MAX_DOCS))
        if not cand:
            return []

        # 正文缺失就跳过，不抛异常：语料重切后 id 可能短暂对不上
        cids: list[str] = []
        docs: list[str] = []
        for cid, _ in cand:
            text = self.texts.get(cid)
            if text:
                cids.append(cid)
                docs.append(text)
        if not docs:
            return []

        try:
            resp = requests.post(
                self.url,
                headers={"Authorization": f"Bearer {API_KEY}",
                         "Content-Type": "application/json"},
                json={
                    "model": self.model,
                    "input": {"query": query, "documents": docs},
                    # 不要回传原文：几十条正文原样回来，纯属浪费带宽
                    "parameters": {"return_documents": False, "top_n": min(k, len(docs))},
                },
                timeout=self.timeout,
            )
            resp.raise_for_status()
            results = resp.json()["output"]["results"]
            return [(cids[r["index"]], float(r["relevance_score"]))
                    for r in results[:k]]
        except Exception:
            self.failures += 1
            return cand[:k]      # 评委缺席：按预赛名次录取
