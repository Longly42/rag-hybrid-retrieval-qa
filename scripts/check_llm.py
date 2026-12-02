"""一条命令验证 LLM / 重排配置能不能用。

为什么需要：
    2026-12-02 那次排查花了不少时间，起因是 ApiReranker 的 except 把 401 吞了，
    评测跑完只打印一句「降级 121 次」，指标看起来正常、其实整条重排没生效。
    换 key、换模型、换供应商之后，先跑这个脚本，比跑一遍全量评测快得多。

用法（项目根目录）：
    python scripts/check_llm.py
    python scripts/check_llm.py --prompt "自定义测试问题"

退出码：0 = 生成可用；1 = 生成不可用（重排只做提示，不影响退出码）
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import requests

from retrieval import rerank_api
from retrieval.rewrite import API_KEY, BASE_URL, MODEL

DEFAULT_PROMPT = "用一句话说明 Python 里 list 和 tuple 的区别"


def mask(key: str) -> str:
    if not key:
        return "（空）"
    return f"{key[:6]}...{key[-4:]}（{len(key)} 位）"


def check_chat(prompt: str) -> bool:
    print("配置")
    print(f"  端点  {BASE_URL}")
    print(f"  模型  {MODEL}")
    print(f"  密钥  {mask(API_KEY)}")
    print()

    if not API_KEY:
        print("[FAIL] 没读到 LLM_API_KEY：检查项目根 .env")
        return False

    url = f"{BASE_URL.rstrip('/')}/chat/completions"
    body = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.25,
        "max_tokens": 300,
    }
    print(f"[1/2] POST {url}")
    t0 = time.perf_counter()
    try:
        resp = requests.post(
            url,
            headers={"Authorization": f"Bearer {API_KEY}", "Content-Type": "application/json"},
            json=body, timeout=60,
        )
    except Exception as e:
        print(f"      网络层失败：{type(e).__name__}: {e}")
        return False
    dt = time.perf_counter() - t0

    if resp.status_code != 200:
        print(f"      HTTP {resp.status_code}  {dt:.1f}s")
        print(f"      {resp.text[:300]}")
        # 把常见的几种失败翻成人话：这两种最好认，也最容易反复踩
        text = resp.text
        if "Arrearage" in text or "overdue" in text.lower():
            print("      → 余额/额度问题：该账号欠费或额度用尽")
        elif "401" in text or "令牌" in text:
            print("      → 密钥无效：确认不是把 id 和 secret 拆开复制、确认没过期")
        elif "model" in text.lower():
            print("      → 模型名可能不对：到控制台核对模型 Code")
        return False

    data = resp.json()
    choice = data["choices"][0]
    msg = choice.get("message", {})
    content = (msg.get("content") or "").strip()
    reasoning = msg.get("reasoning_content") or ""
    usage = data.get("usage", {})

    print(f"      HTTP 200  {dt:.1f}s  finish={choice.get('finish_reason')}")
    print(f"      回答：{content[:80] or '（空）'}")
    if reasoning:
        print(f"      思考链：{len(reasoning)} 字（该模型默认带思考，thinking=disabled 不被接受）")
    print(f"      tokens：prompt {usage.get('prompt_tokens')} / completion {usage.get('completion_tokens')}")

    if not content:
        print("      [FAIL] content 为空：多半是 max_tokens 被思考链吃满了，调大再试")
        return False
    print("      [PASS]")
    return True


def check_rerank() -> None:
    print()
    print("[2/2] 重排")
    if not rerank_api.RERANK_API_KEY:
        print("      未配置 RERANK_API_KEY → API 重排不可用")
        print("      检索对比请用 --mode rrf_rerank（本地 bge-reranker，免费）")
        return
    print(f"      端点  {rerank_api.RERANK_URL}")
    print(f"      模型  {rerank_api.RERANK_MODEL}")
    print(f"      密钥  {mask(rerank_api.RERANK_API_KEY)}")
    try:
        resp = requests.post(
            rerank_api.RERANK_URL,
            headers={"Authorization": f"Bearer {rerank_api.RERANK_API_KEY}",
                     "Content-Type": "application/json"},
            json={"model": rerank_api.RERANK_MODEL,
                  "input": {"query": "怎么读文件", "documents": ["用 open 打开文件", "列表排序"]},
                  "parameters": {"return_documents": False, "top_n": 2}},
            timeout=30,
        )
    except Exception as e:
        print(f"      网络层失败：{type(e).__name__}: {e}")
        return
    if resp.status_code == 200:
        print(f"      [PASS] HTTP 200，返回 {len(resp.json()['output']['results'])} 条")
    else:
        print(f"      [FAIL] HTTP {resp.status_code}  {resp.text[:200]}")


def main() -> None:
    ap = argparse.ArgumentParser(description="LLM / 重排配置自检")
    ap.add_argument("--prompt", default=DEFAULT_PROMPT)
    args = ap.parse_args()

    ok = check_chat(args.prompt)
    check_rerank()
    print()
    print("生成通路：" + ("可用" if ok else "不可用"))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
