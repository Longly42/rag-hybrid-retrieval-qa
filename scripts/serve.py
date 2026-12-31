"""HTTP 层：把 stream_answer() 的事件推成 SSE。

为什么用 StreamingResponse 而不是 WebSocket：
    单向、一问一答、客户端不需要中途再发东西。SSE 走的是普通 HTTP，
    不需要协议升级，浏览器原生 EventSource 就能消费，反向代理也认得。
    WebSocket 要处理握手、心跳帧、重连逻辑，在这个场景里全是纯负担。

为什么同时留 GET 和 POST 两个入口：
    EventSource 只支持 GET、不能带请求体、不能加自定义头 —— 这是它的硬限制，
    不是本项目的取舍。所以 GET /ask?q=... 留给 EventSource 和 curl 冒烟；
    多轮对话必须带 history，塞不进 URL，只能 POST + fetch 读流。
    两条路调同一个生成器，行为必须一致，否则换个调用方式结果就变。

为什么模型要在 lifespan 里建一次：
    向量模型首次加载约 10 秒，cross-encoder 再几秒。如果每个请求都建一遍，
    服务刚起来那十秒所有请求都会超时，并发两个还会重复吃显存。
    放进 lifespan，启动付一次代价，之后每个请求只做检索（0.25~0.8s）。

为什么先推一个注释行：
    SSE 里以 ":" 开头的是注释，浏览器不派发事件，但字节会立刻到。
    检索那 0.25~0.8s 一个事件都没有，某些代理会判定连接空闲直接掐掉。
    先发 ": connected" 把连接坐实，比事后补心跳便宜得多。

为什么前端页面单独放到 web/index.html：
    塞进 Python 三引号字符串里改一次要重启服务，还会撞上转义和花括号。
    现在每次请求现读文件，改完刷新浏览器就生效。副作用是改了 HTML 不用重启。

并发怎么挡：
    生成器是同步的，FastAPI 会把它丢进线程池，同一时刻两个请求会抢同一个
    向量模型和同一块显存。这里用一把信号量把「检索 + 生成」串行化，
    并发数默认 1，可由 --max-concurrency / RAG_MAX_CONCURRENCY 调。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from collections import Counter, defaultdict
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.eval import build_retriever  # noqa: E402，检索器组装只此一处
from scripts.search import load_corpus  # noqa: E402
from src.generate.context import ChunkStore, ContextBuilder  # noqa: E402
from src.generate.stream import Event, stream_answer  # noqa: E402
from src import db  # noqa: E402
from src.db import crud  # noqa: E402

CORPUS = ROOT / "data" / "corpus.jsonl"
EVAL = ROOT / "data" / "eval" / "qa.jsonl"
WEB = ROOT / "web" / "index.html"
MODE = "rrf_rerank"
MAX_N = 10          # 拼装条数上限：再多就混噪音，还容易撑爆 6000 token 预算

# nginx 默认会把上游的响应攒满一个 buffer 才转发，SSE 到那儿就变成
# 「等 8 秒然后一次性刷出来」，跟不流式没区别。X-Accel-Buffering 是关掉它的开关。
SSE_HEADERS = {
    "Cache-Control": "no-cache, no-transform",
    "Connection": "keep-alive",
    "X-Accel-Buffering": "no",
}

# 前端同源部署（fetch 相对路径），本来不需要跨域。默认只放行本机，
# 真要放开具体域用 RAG_CORS_ORIGINS（逗号分隔）；配 "*" 才等于全放开。
def _cors_origins() -> list[str]:
    raw = os.environ.get("RAG_CORS_ORIGINS", "").strip()
    return [o.strip() for o in raw.split(",") if o.strip()] or [
        "http://127.0.0.1:8000", "http://localhost:8000",
    ]


# 信号量在 lifespan 里按 --max-concurrency 建；离线验收不跑 lifespan，
# 这里给一把默认 1 的兜底，保证直接调生成器也不会抢显存。
_GEN_SEM_FALLBACK = threading.Semaphore(1)


def _gen_sem() -> threading.Semaphore:
    return getattr(app.state, "gen_sem", None) or _GEN_SEM_FALLBACK

# 指代标记：命中才把上一问拼进检索 query，见下面的 retrieval_query()
LOOKBACK_MARKS = ("那", "它", "这个", "那个", "上面", "刚才", "前一步", "接着", "还有")


# ---------------- 知识库画像 ----------------
# 给左侧面板用。全部从语料现算，不写死数字 —— 语料重切一次，
# 这里的手写常量就会变成谎话，而面板正是用来让人相信系统知道自己有什么的。
def classify(doc_id: str) -> str:
    if doc_id.startswith("docs.python.org"):
        return "tutorial" if "/tutorial/" in doc_id else "library"
    if doc_id.startswith("docs.djangoproject.com"):
        return "django"
    if "vuejs" in doc_id:
        return "vue"
    return "days"


# (key, 显示名, 一句话描述, 色标)  顺序就是面板里的展示顺序
SOURCE_META = [
    ("library",  "Python 标准库", "docs.python.org 中文版", "#378ADD"),
    ("django",   "Django 5.2",   "docs.djangoproject.com 中文文档", "#0F6E56"),
    ("vue",      "Vue 3",        "vuejs-translations 中文文档", "#639922"),
    ("days",     "Python-100-Days", "GitHub 实战教程（含 Django 商业项目）", "#BA7517"),
    ("tutorial", "Python 官方教程", "docs.python.org 入门教程", "#7F77DD"),
]

KIND_LABEL = {"concept": "概念", "symptom": "报错排查",
              "identifier": "配置项", "howto": "怎么做"}


def short_topic(t: str) -> str:
    """标题压成标签：'os --- 多种操作系统接口' -> 'os'。

    这里只做结构切分，**不按字数硬截** —— 中文标题截在字中间（「编写你的第一个
    Djang…」）比长一点更难看。真正的视觉截断交给前端 CSS 的 text-overflow，
    悬停还能看全称。只在极端长度（24 字以上）才兜底截一下。
    """
    t = t.split("---")[0].split("——")[0].strip() or t
    return t if len(t) <= 24 else t[:24] + "…"


def load_examples(eval_path: Path, per_kind: int = 2) -> list[dict]:
    """示例问题直接从评测集里取 —— 这些题是真跑过指标的，不是编的漂亮话。"""
    buckets: dict[str, list[str]] = defaultdict(list)
    with eval_path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if r.get("negative"):       # 负样本是「库里没答案」的题，别当示例
                continue
            k = r.get("kind", "")
            if len(buckets[k]) < per_kind:
                buckets[k].append(r.get("query", ""))
    out: list[dict] = []
    for k in ("symptom", "concept", "identifier", "howto"):
        for q in buckets.get(k, []):
            out.append({"kind": k, "label": KIND_LABEL.get(k, k), "q": q})
    return out


def build_corpus_stats(corpus_path: Path, eval_path: Path) -> dict:
    chunks: Counter = Counter()
    docs: dict[str, set] = defaultdict(set)
    topics: dict[str, Counter] = defaultdict(Counter)

    with corpus_path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            did = r.get("doc_id", "")
            key = classify(did)
            chunks[key] += 1
            docs[key].add(did)
            tp = (r.get("title_path") or "").split(">")[0].strip()
            if tp:
                topics[key][short_topic(tp)] += 1

    sources = [
        {"key": key, "name": name, "desc": desc, "color": color,
         "docs": len(docs[key]), "chunks": chunks[key],
         "topics": [t for t, _ in topics[key].most_common(6)]}
        for key, name, desc, color in SOURCE_META if chunks.get(key)
    ]
    return {
        "total_docs": sum(len(v) for v in docs.values()),
        "total_chunks": sum(chunks.values()),
        "sources": sources,
        "examples": load_examples(eval_path),
    }


# ---------------- 多轮：检索 query 的指代处理 ----------------
def retrieval_query(q: str, history: list[dict]) -> str:
    """短问题 + 指代标记时，把上一问拼进来再检索。

    为什么不调 LLM 做指代消解：
        rewrite.py 那条路一次 5 秒（见 experiments.md），多轮里每问都加 5 秒，
        体验直接崩。这里是零成本启发式：只在「确实像接着上一句问」时拼，
        拼错了顶多检索偏一点，不会比现在更糟。
    为什么门限是 20 字：
        长问题一般自带完整主语，再拼上一问反而稀释 BM25 的 IDF。
    """
    if not history or len(q) > 20:
        return q
    if not any(w in q for w in LOOKBACK_MARKS):
        return q
    prev = [m.get("content", "") for m in history
            if m.get("role") == "user" and m.get("content")]
    if not prev:
        return q
    return f"{prev[-1]} {q}"


@asynccontextmanager
async def lifespan(app: FastAPI):
    ns = SimpleNamespace(mode=MODE, k1=1.5, b=0.75, depth=50, rrf_k=60,
                         rebuild=False, rewrite=0, no_title=False)
    app.state.gen_sem = threading.Semaphore(max(1, int(os.environ.get("RAG_MAX_CONCURRENCY", "1"))))
    t0 = time.perf_counter()
    rows = load_corpus(CORPUS)
    app.state.store = ChunkStore(CORPUS)
    app.state.retriever = build_retriever(ns, rows, CORPUS)
    # 预热：把这十秒从「第一个用户」挪到「服务启动」
    app.state.retriever.search("预热", 1)
    app.state.corpus_stats = build_corpus_stats(CORPUS, EVAL)
    app.state.warm_ms = (time.perf_counter() - t0) * 1000
    st = app.state.corpus_stats
    print(f"[serve] 就绪 {app.state.warm_ms / 1000:.1f}s · "
          f"{st['total_docs']} 篇 / {st['total_chunks']} 块 · "
          f"{len(st['sources'])} 个源 · 模式 {MODE}", flush=True)
    # MySQL 是旁路：连不上只关掉记录功能，问答照常跑。
    # 绝不能让数据库故障把一个本来健康的 RAG 服务拖成 500。
    try:
        info = db.ping()
        app.state.db_ok = True
        print(f"[serve] MySQL {info['v']} / {info['db']} 已连接", flush=True)
    except Exception as e:
        app.state.db_ok = False
        print(f"[serve] MySQL 不可用（{type(e).__name__}），会话/日志关闭，"
              "问答不受影响", flush=True)
    yield
    print("[serve] 退出", flush=True)


app = FastAPI(title="RAG 文档问答", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins(),
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


def persist_turn(pid: str | None, q: str, rq: str, n: int,
                 hits: list, done: dict | None, error: dict | None,
                 retrieve_ms: float, total_ms: float) -> None:
    """把一轮问答写进 MySQL。失败只打日志，绝不往外抛 —— 见 lifespan 里的降级说明。"""
    if not app.state.db_ok or not pid:
        return
    try:
        crud.append_message(pid, "user", q)

        hit_ids = [h[0] for h in hits if h and h[0]]
        top1 = float(hits[0][1]) if hits and len(hits[0]) > 1 else None
        if done:
            text = done.get("text", "")
            crud.append_message(
                pid, "assistant", text,
                retrieval_query=rq if rq != q else None,
                cited_chunk_ids=done.get("chunk_ids") or [],
                latency_ms=int(done.get("total_ms") or total_ms),
                refused=bool(done.get("refused")),
                citation_valid=not bool(done.get("invalid")),
            )
            refused = bool(done.get("refused"))
            citation_valid = not bool(done.get("invalid"))
            gen_ms = int(done.get("gen_ms") or 0)
        else:
            text = (error or {}).get("partial", "")
            crud.append_message(pid, "assistant", text or "[生成失败]")
            refused, citation_valid, gen_ms = None, None, 0

        crud.log_query(
            pid=pid, query=q, retrieval_query=rq, n_requested=n,
            hit_chunk_ids=hit_ids, top1_score=top1,
            retrieve_ms=int(retrieve_ms), generate_ms=gen_ms,
            total_ms=int(total_ms), refused=refused,
            citation_valid=citation_valid,
        )
    except Exception as e:
        # 数据库是旁路，写失败只提醒，不能影响已经流给用户的答案
        print(f"[db] 记录失败（不影响回答）：{type(e).__name__}: {e}", flush=True)


def event_lines(q: str, n: int, thinking: bool, history: list[dict] | None = None,
                pid: str | None = None):
    """一次问答 -> SSE 文本行。同步生成器，FastAPI 会自动丢进线程池。"""
    # 先占住连接，见模块开头「为什么先推一个注释行」
    yield ": connected\n\n"

    # 检索和生成都要碰同一份向量模型/显存，用信号量串行化（并发数见 lifespan）
    with _gen_sem():
        retriever = app.state.retriever
        t_start = time.perf_counter()
        hits: list = []
        rq = q
        done: dict | None = None
        error: dict | None = None
        try:
            rq = retrieval_query(q, history or [])
            hits = retriever.search(rq, max(n, 5))
            # builder 很轻（只持有 store 引用），按请求新建才能支持运行时改 n
            asm = ContextBuilder(app.state.store, n=n).build(q, hits, history=history)
        except Exception as e:
            # 检索阶段出错时 stream_answer 还没启动，得在这里自己造 error 事件
            error = {"stage": "retrieve", "message": f"{type(e).__name__}: {e}",
                     "partial": "", "interrupted": None, "thinking_chars": 0,
                     "finish_reason": None, "t_ms": 0.0}
            yield Event("error", error).sse()
            persist_turn(pid, q, rq, n, hits, None, error, 0.0,
                         (time.perf_counter() - t_start) * 1000)
            return

        retrieve_ms = (time.perf_counter() - t_start) * 1000

        # 检索 query 和原问题不一样时告诉前端一声，方便排查「为什么召回的是这几条」
        if rq != q:
            yield Event("meta", {"retrieval_query": rq,
                                 "note": "短问题含指代，已拼接上一问做检索"}).sse()

        try:
            for ev in stream_answer(asm, emit_thinking=thinking):
                if ev.kind == "done":
                    done = ev.as_dict()
                elif ev.kind == "error":
                    error = ev.as_dict()
                yield ev.sse()
        finally:
            # 客户端中途断开时 GeneratorExit 会从 yield 处抛出。放外面会让这一轮
            # 问答的日志凭空消失；放 finally 里即使答案不完整，痕迹也留得住。
            persist_turn(pid, q, rq, n, hits, done, error, retrieve_ms,
                         (time.perf_counter() - t_start) * 1000)


# ---------------- 多 Agent 模式（step18） ----------------
AGENT_MAX_ROUNDS = 4


def build_agent_orchestrator(retriever, store, *, n: int = 5, budget: int = 6000, max_rounds: int = 2):
    """按请求组装 Orchestrator：只新建轻量对象（AgentRetriever / ContextBuilder / Orchestrator），
    检索器与 ChunkStore 复用服务启动时已加载的那一份，不重复占显存。"""
    from src.agent.orchestrator import Orchestrator
    from src.agent.retriever import AgentRetriever

    agent_retriever = AgentRetriever(retriever, k=5, store=store)
    builder = ContextBuilder(store, n=n, budget=budget)
    return Orchestrator(agent_retriever, builder, max_rounds=max_rounds)


def _agent_sse(ev: dict) -> str:
    """一条轨迹事件 -> SSE 文本行。事件名直接用角色名（planner / retriever / executor /
    critic / final），负载与 runs/agent 下的 JSONL 同构；额外带 kind 字段，让
    fetch+getReader 的消费方也能直接 switch(data.kind)，不必再猜一次。"""
    role = str(ev.get("role") or "message")
    data = {k: v for k, v in ev.items() if k != "role"}
    payload = json.dumps({"kind": role, **data}, ensure_ascii=False, default=str)
    return f"event: {role}\ndata: {payload}\n\n"


def agent_event_lines(question: str, *, history: list[dict] | None = None,
                      orchestrator=None, build=None):
    """多 Agent 问答 -> SSE 文本行（step18）。

    为什么丢后台线程 + queue：Orchestrator.run 是同步阻塞的（Planner / Executor / Critic
    各一次 LLM 调用），同步生成器里没法边跑边 yield；on_event 回调把每条事件塞进 queue，
    这个生成器在另一边取出推给客户端。顺序固定 planner → retriever → (executor → critic)*
    → final；链路异常折成 error 事件（stage=agent），不让连接挂死或抛 500。
    orchestrator / build 可注入：离线验收不启动模型、不调 LLM。
    """
    import queue
    import threading

    yield ": connected\n\n"
    if orchestrator is None:
        orchestrator = build() if build is not None else build_agent_orchestrator(
            app.state.retriever, app.state.store, max_rounds=2)

    box: "queue.Queue[tuple[str, object]]" = queue.Queue()

    def worker() -> None:
        try:
            # 和单 Agent 共用同一把信号量，多路检索也碰向量模型/显存
            with _gen_sem():
                orchestrator.run(
                    question,
                    history=history,
                    on_event=lambda ev: box.put(("event", dict(ev))),
                )
        except Exception as exc:  # 链路异常不能让连接挂死：折成 error 事件后结束
            box.put(("error", exc))
        finally:
            box.put(("end", None))

    threading.Thread(target=worker, daemon=True, name="agent-query").start()
    while True:
        kind, payload = box.get()
        if kind == "end":
            break
        if kind == "event":
            yield _agent_sse(payload)
        elif kind == "error":
            yield Event("error", {
                "stage": "agent",
                "message": f"{type(payload).__name__}: {payload}",
            }).sse()


@app.get("/health")
def health():
    """给前端和运维用的探针。warm_ms 能看出这次启动是不是又慢回去了。"""
    return {"ok": True, "chunks": len(app.state.store),
            "warm_ms": round(app.state.warm_ms, 1), "mode": MODE,
            "db": bool(getattr(app.state, "db_ok", False))}


def need_db() -> None:
    if not getattr(app.state, "db_ok", False):
        raise HTTPException(503, "MySQL 未连接，会话功能不可用")


class SessionIn(BaseModel):
    first_q: str = ""


@app.post("/session")
def session_new(body: SessionIn | None = None):
    """建一个会话，返回 public_id。前端存在 localStorage 里。"""
    need_db()
    pid = crud.new_session((body.first_q if body else "") or "")
    return {"public_id": pid}


@app.get("/sessions")
def session_list():
    need_db()
    return crud.list_sessions()


@app.get("/session/{pid}")
def session_get(pid: str):
    need_db()
    return {"messages": crud.get_messages(pid)}


@app.delete("/session/{pid}")
def session_delete(pid: str):
    need_db()
    return {"deleted": crud.delete_session(pid)}


@app.get("/corpus")
def corpus():
    """知识库画像：左侧面板的全部数据来源。启动时算一次，之后只读。"""
    return app.state.corpus_stats


@app.get("/ask")
def ask_get(q: str, n: int = 5, thinking: bool = True):
    """给 EventSource / curl 用。它带不了请求体，所以这一路只能单轮。"""
    q = q.strip()
    if not q:
        raise HTTPException(400, "q 不能为空")
    return StreamingResponse(
        event_lines(q, max(1, min(n, MAX_N)), thinking),
        media_type="text/event-stream",
        headers=SSE_HEADERS,
    )


class MsgIn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field("", max_length=8000)


class AskIn(BaseModel):
    # 2000 字上限不是拍脑袋：prompt 预算 6000 token，问题超过这个长度
    # 就把证据挤出去了，最后答得差还找不到原因
    q: str = Field(..., min_length=1, max_length=2000)
    n: int = Field(5, ge=1, le=MAX_N)
    thinking: bool = True
    # 20 条上限兜底：ContextBuilder 只取最后 4 条，但别让请求体无限大
    history: list[MsgIn] = Field(default_factory=list, max_length=20)
    # 可选：给了就落库。DB 不可用时这个字段被静默忽略，问答照常。
    session: str | None = None


@app.post("/ask")
def ask_post(body: AskIn):
    """多轮走这条：history 塞进 body，长问题也不怕把 URL 撑爆。"""
    return StreamingResponse(
        event_lines(body.q.strip(), body.n, body.thinking,
                    [m.model_dump() for m in body.history],
                    pid=body.session),
        media_type="text/event-stream",
        headers=SSE_HEADERS,
    )


class AgentIn(BaseModel):
    q: str = Field(..., min_length=1, max_length=2000)
    n: int = Field(5, ge=1, le=MAX_N)
    max_rounds: int = Field(2, ge=1, le=AGENT_MAX_ROUNDS)
    history: list[MsgIn] = Field(default_factory=list, max_length=20)


@app.post("/agent")
def agent_post(body: AgentIn):
    """多 Agent 模式（step18）：SSE 推 planner / retriever / executor / critic / final。

    和 /ask 的差别：不做流式正文（终稿在 final 事件里一次性给），但过程透明——
    拆了什么子问题、补查了什么、Critic 第几轮判了什么都在事件里。
    不写 MySQL 会话表（多 Agent 目前是演示/评测入口，单 Agent 才是线上主路径）。"""
    q = body.q.strip()
    if not q:
        raise HTTPException(400, "q 不能为空")
    return StreamingResponse(
        agent_event_lines(
            q,
            history=[m.model_dump() for m in body.history],
            build=lambda: build_agent_orchestrator(
                app.state.retriever, app.state.store,
                n=body.n, max_rounds=body.max_rounds),
        ),
        media_type="text/event-stream",
        headers=SSE_HEADERS,
    )


@app.get("/agent")
def agent_get(q: str, n: int = 5, max_rounds: int = 2):
    """单轮版（给 curl / EventSource 用；多轮走 POST /agent 带 history）。"""
    q = q.strip()
    if not q:
        raise HTTPException(400, "q 不能为空")
    n = max(1, min(n, MAX_N))
    max_rounds = max(1, min(max_rounds, AGENT_MAX_ROUNDS))
    return StreamingResponse(
        agent_event_lines(
            q,
            build=lambda: build_agent_orchestrator(
                app.state.retriever, app.state.store, n=n, max_rounds=max_rounds),
        ),
        media_type="text/event-stream",
        headers=SSE_HEADERS,
    )


@app.get("/", response_class=HTMLResponse)
def index():
    if not WEB.exists():
        raise HTTPException(500, f"缺少前端页面：{WEB}")
    # 每次现读：改完 HTML 刷新浏览器就生效，不用重启服务
    return HTMLResponse(WEB.read_text(encoding="utf-8"))


if __name__ == "__main__":
    import uvicorn

    ap = argparse.ArgumentParser(description="RAG 问答 HTTP 服务（SSE）")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--mode", default="rrf_rerank",
                    choices=("bm25", "vector", "rrf", "rrf_rerank", "rrf_rerank_api"))
    ap.add_argument("--max-concurrency", type=int, default=1,
                    help="同时跑几路检索+生成，默认 1，防止抢同一块显存")
    args = ap.parse_args()

    MODE = args.mode
    os.environ["RAG_MAX_CONCURRENCY"] = str(max(1, args.max_concurrency))
    print(f"[serve] http://{args.host}:{args.port}  （模式 {MODE}）", flush=True)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
