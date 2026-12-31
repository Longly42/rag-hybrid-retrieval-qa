"""查询改写：把口语问题翻译成「文档里会用的词」。

为什么要有这一层：
    评测里 6 条召回缺口的归因显示，其中 2 条是纯词面缺口 —— query 说
    「中文变成反斜杠」，文档里写的是 ensure_ascii；两边没有一个共同词，
    BM25 结构上够不着，向量语义也差几名。人查这种问题会换个词再搜一次，
    这个动作交给 LLM 做就是查询改写。

为什么放在初筛之前、用 RRF 融合多个变体：
    改写出的 N 条变体各自走一遍初筛检索，名次用第二轮 RRF 融合。
    选 RRF 而不是分数相加，是因为不同变体的分数量纲不可比（BM25 分和
    余弦分尚且如此，变体之间更甚）；名次融合天然无量纲问题。
    改写必须发生在初筛之前 —— 重排只能给已有候选排序，救不了没进池子的。

为什么失败时静默降级、不抛异常：
    没配 key、网络抖了、模型返回了不合规范的 JSON，任何一种情况下
    「不重写」都好过「整个评测跑一半崩掉」。降级路径返回原 query，
    指标等价于没开改写，不会更差。

配置（环境变量或项目根 .env，.env 不进 git）：
    LLM_API_KEY   必填，没有则改写自动关闭
    LLM_BASE_URL  OpenAI 兼容地址，默认智谱 https://open.bigmodel.cn/api/paas/v4
    LLM_MODEL     默认 glm-5.3-flashx（智谱，3000 万免费 token）

    这一组变量是「生成 + 改写」共用的唯一配置源：src/generate/answer.py 直接
    从这里 import，改供应商只改 .env，不动代码。重排不在这里配 —— 它有自己
    的 RERANK_* 三个变量（见 rerank_api.py），因为供应商往往不是同一家。
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[2]


def load_env() -> None:
    """把项目根 .env 灌进 os.environ（幂等，已有环境变量优先）。

    抽成函数是为了让 rerank_api.py 也能调用：它原来靠 import 本模块产生副作用
    来触发解析，一旦哪天它不再 import 这里的 API_KEY，配置就会变成「读不到但不报错」。
    显式调用比依赖 import 顺序稳。

    只支持 KEY=VALUE 与 # 注释，不引入 python-dotenv 依赖。
    值里的引号剥掉；已有环境变量优先级高于 .env（方便临时覆盖）。
    """
    path = ROOT / ".env"
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, _, v = line.partition("=")
        os.environ.setdefault(k.strip(), v.strip().strip("'\""))


load_env()

API_KEY = os.environ.get("LLM_API_KEY", "")
BASE_URL = os.environ.get("LLM_BASE_URL", "https://open.bigmodel.cn/api/paas/v4")
MODEL = os.environ.get("LLM_MODEL", "glm-5.3-flashx")
TIMEOUT = 20  # 秒。改写挡在检索前面，超时宁可不改写也不能卡死整条链路


def _thinking_field() -> dict:
    """OpenAI 兼容接口的 enable_thinking 开关，可选，默认不传。

    qwen4-max 不认这个字段，所以默认留空、基线行为不变；换 deepseek-v4.1-flash
    这类默认带思考链的模型时，在 .env 设 LLM_ENABLE_THINKING=false，
    生成、流式、Planner、Critic 四处会同时带上它，省 token 也防止思考吃光
    max_tokens 导致空正文。设为 true 则显式打开。
    """
    raw = os.environ.get("LLM_ENABLE_THINKING", "").strip().lower()
    if raw in ("false", "0", "no"):
        return {"enable_thinking": False}
    if raw in ("true", "1", "yes"):
        return {"enable_thinking": True}
    return {}


CHAT_EXTRA = _thinking_field()

_PROMPT = """你是搜索查询改写器。把用户的中文技术问题改写成 {n} 条适合在技术文档库中检索的查询。

要求：
1. 把口语表述替换成文档里的术语和函数名/配置项（例如「中文变成反斜杠」应联想到 json.dumps 的 ensure_ascii 参数）
2. 中英混合都可以，关键标识符保留英文原文
3. 各条变体从不同角度覆盖：字面关键词、可能的概念名、可能的报错信息
4. 只输出一个 JSON 字符串数组，不要任何其他文字

用户问题：{query}"""


def rewrite_query(query: str, n: int = 3) -> list[str]:
    """返回 n 条改写变体（含原 query 本身）。任何失败都降级为 [query]。"""
    if not API_KEY:
        return [query]          # 没配 key：改写层等于透明
    try:
        resp = requests.post(
            f"{BASE_URL.rstrip('/')}/chat/completions",
            headers={"Authorization": f"Bearer {API_KEY}"},
            json={
                "model": MODEL,
                "messages": [{"role": "user",
                              "content": _PROMPT.format(n=n, query=query)}],
                "temperature": 0.2,
            },
            timeout=TIMEOUT,
        )
        resp.raise_for_status()
        text = resp.json()["choices"][0]["message"]["content"].strip()
        # 模型偶尔会裹一层 ```json 围栏，剥掉再解析
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
        variants = json.loads(text)
        if not isinstance(variants, list):
            return [query]
        out = [query]
        for v in variants:
            if isinstance(v, str) and v.strip() and v.strip() not in out:
                out.append(v.strip())
        return out[:n + 1]      # 原 query + 最多 n 条变体
    except Exception:
        # 网络超时 / 格式不合 / 余额不足 —— 一律降级，理由写在模块 docstring
        return [query]


class QueryRewrite:
    """包装一个初筛检索器：N 条变体各自检索，名次用第二轮 RRF 融合。

    对外仍是 search(query, k)，签名与 BM25Index / VectorIndex / RRFFusion /
    Reranker 完全一致 —— 所以可以被 Reranker 再包一层。
    """

    def __init__(self, base, n: int = 3, depth: int = 50, fuse_k: int = 60):
        self.base = base
        self.n = n
        self.depth = depth
        self.fuse_k = fuse_k

    def search(self, query: str, k: int = 5) -> list[tuple[str, float]]:
        d = max(k, self.depth)          # 同 Reranker：池子不能比 k 还小
        variants = rewrite_query(query, self.n)
        if len(variants) == 1:
            # 没有变体（无 key / 失败降级）：直接透传，省一次融合开销
            return self.base.search(query, k)

        ranks: dict[str, list[int]] = {}
        for v in variants:
            for r, (cid, _) in enumerate(self.base.search(v, d), 1):
                ranks.setdefault(cid, []).append(r)
        # 跨变体 RRF：一个候选在越多变体里排名越靠前，分越高
        scored = [(cid, sum(1.0 / (self.fuse_k + r) for r in rs))
                  for cid, rs in ranks.items()]
        scored.sort(key=lambda x: -x[1])
        return scored[:k]
