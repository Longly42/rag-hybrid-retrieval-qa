"""会话 / 消息 / 问答日志的读写。

为什么 public_id 用 UUID 而不是自增 id：
    前端 localStorage 里存的就是它。自增 id 会泄露「这个系统一共才 3 个用户」，
    而且未来加登录时，用户之间猜 id 就能看到别人的会话。UUID 无信息量，够用。

为什么 assistant 消息和 query_log 都要写：
    前者是给用户看的对话记录（可能被删），后者是给指标用的样本（只增不删）。
    分开存是故意的冗余，见 schema.sql 里 query_log 不挂外键的注释。
"""

from __future__ import annotations

import uuid

from . import jd, session


def new_session(first_q: str = "") -> str:
    """建会话，返回 public_id。"""
    pid = str(uuid.uuid4())
    title = first_q.strip()[:40]
    with session() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "INSERT INTO session (public_id, title) VALUES (%s, %s)",
                (pid, title),
            )
    return pid


def touch_session(pid: str, title: str | None = None) -> None:
    with session() as conn:
        with conn.cursor() as cur:
            if title:
                cur.execute(
                    "UPDATE session SET title=%s, updated_at=CURRENT_TIMESTAMP(3) "
                    "WHERE public_id=%s", (title[:40], pid))
            else:
                cur.execute(
                    "UPDATE session SET updated_at=CURRENT_TIMESTAMP(3) "
                    "WHERE public_id=%s", (pid,))


def list_sessions(limit: int = 30) -> list[dict]:
    with session() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT public_id, title, message_count, updated_at "
                "FROM session ORDER BY updated_at DESC LIMIT %s", (limit,))
            return cur.fetchall()


def get_messages(pid: str) -> list[dict]:
    with session() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT m.id, m.role, m.content, m.created_at, "
                "m.cited_chunk_ids, m.refused, m.latency_ms "
                "FROM message m JOIN session s ON s.id=m.session_id "
                "WHERE s.public_id=%s ORDER BY m.id", (pid,))
            return cur.fetchall()


def append_message(
    pid: str,
    role: str,
    content: str,
    *,
    retrieval_query: str | None = None,
    cited_chunk_ids: list[str] | None = None,
    latency_ms: int | None = None,
    refused: bool | None = None,
    citation_valid: bool | None = None,
) -> int:
    """追加一条消息并同步 session 计数。返回 message.id。"""
    with session() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT id FROM session WHERE public_id=%s", (pid,))
            row = cur.fetchone()
            if not row:
                raise KeyError(f"会话不存在：{pid}")
            sid = row["id"]
            cur.execute(
                "INSERT INTO message (session_id, role, content, retrieval_query, "
                "cited_chunk_ids, latency_ms, refused, citation_valid) "
                "VALUES (%s,%s,%s,%s,%s,%s,%s,%s)",
                (sid, role, content, retrieval_query,
                 jd(cited_chunk_ids or []),
                 latency_ms,
                 None if refused is None else int(refused),
                 None if citation_valid is None else int(citation_valid)),
            )
            mid = cur.lastrowid
            cur.execute(
                "UPDATE session SET message_count=message_count+1, "
                "updated_at=CURRENT_TIMESTAMP(3) WHERE id=%s", (sid,))
            return mid


def log_query(
    *,
    pid: str | None,
    query: str,
    retrieval_query: str,
    n_requested: int,
    hit_chunk_ids: list[str],
    top1_score: float | None,
    retrieve_ms: int | None,
    generate_ms: int | None,
    total_ms: int | None,
    refused: bool | None,
    citation_valid: bool | None,
) -> int:
    """写一条问答日志。session_id 弱关联，会话删了日志还在。"""
    sid = None
    if pid:
        with session() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT id FROM session WHERE public_id=%s", (pid,))
                row = cur.fetchone()
                sid = row["id"] if row else None
    with session() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "INSERT INTO query_log (session_id, query, retrieval_query, "
                "n_requested, hit_chunk_ids, top1_score, retrieve_ms, generate_ms, "
                "total_ms, refused, citation_valid) "
                "VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)",
                (sid, query[:2000], retrieval_query[:2000], n_requested,
                 jd(hit_chunk_ids), top1_score, retrieve_ms, generate_ms, total_ms,
                 None if refused is None else int(refused),
                 None if citation_valid is None else int(citation_valid)),
            )
            return cur.lastrowid


def delete_session(pid: str) -> bool:
    with session() as conn:
        with conn.cursor() as cur:
            cur.execute("DELETE FROM session WHERE public_id=%s", (pid,))
            return cur.rowcount > 0


def corpus_stats_from_db() -> dict | None:
    """从库里统计语料规模；库为空时返回 None，让调用方回退到文件。"""
    with session() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) AS n FROM chunk")
            chunks = cur.fetchone()["n"]
            if not chunks:
                return None
            cur.execute("SELECT COUNT(*) AS n FROM document WHERE status=1")
            docs = cur.fetchone()["n"]
            return {"docs": docs, "chunks": chunks}
