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

# .env 的解析只在 rewrite.py 里做一份（load_env 幂等）。
# 这里显式调用，而不是靠 import 本模块的副作用 —— 依赖 import 顺序的配置
# 一旦被谁调换，就会变成「读不到但不报错」，最难查。
from .rewrite import load_env

ROOT = Path(__file__).resolve().parents[2]

load_env()

# 重排单独一套凭据，不与生成的 LLM_API_KEY 共用：
# 生成可能已经换成智谱，而重排还留在百炼；混用会把 401 伪装成「降级」。
# 三项都留空 = 没配重排，ApiReranker 会明确声明不可用，退回初筛名次。
RERANK_API_KEY = os.environ.get("RERANK_API_KEY", "")
# 智谱没有 text-rerank 服务，所以默认端点仍是百炼的（充值后可用）
RERANK_URL = os.environ.get("RERANK_URL") or (
    "https://dashscope.aliyuncs.com/api/v1/services/rerank/text-rerank/text-rerank"
)
RERANK_MODEL = os.environ.get("RERANK_MODEL") or "qwen3.7-text-rerank"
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
        self.first_error = None  # 首次失败原因，原来异常被吞掉，只能看到「降级 N 次」
        self.enabled = bool(RERANK_API_KEY)
        if not self.enabled:
            # 与其在 120 条查询里静默降级 120 次，不如开局就说清楚
            print("⚠ 未配置 RERANK_API_KEY：API 重排不可用，"
                  "将按初筛名次录取。检索对比请改用 --mode rrf_rerank（本地重排，免费）")

    def search(self, query: str, k: int = 5) -> list[tuple[str, float]]:
        if not self.enabled:
            return self.base.search(query, k)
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

        resp = None
        try:
            resp = requests.post(
                self.url,
                headers={"Authorization": f"Bearer {RERANK_API_KEY}",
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
        except Exception as e:
            self.failures += 1
            if self.first_error is None:
                # 留第一条的完整原因：欠费/401/端点写错，光标「降级 N 次」是查不出来的
                detail = f"{type(e).__name__}: {e}"
                if resp is not None:
                    detail += f" | HTTP {resp.status_code} {resp.text[:160]}"
                self.first_error = detail
            return cand[:k]      # 评委缺席：按预赛名次录取
