"""MySQL 数据层：会话 / 消息 / 语料元数据 / 问答日志。

为什么单独一层：
    serve.py 只管 HTTP，eval.py 只管指标。两边都要用同一套连接和建表逻辑，
    散在多处就会出现「服务连的是 A 库、评测连的是 B 库」这种最难查的错。
    所有 SQL 落在这里，上层只调函数。

为什么不引 SQLAlchemy：
    这个项目只有 5 张表、十几条 SQL。ORM 的收益覆盖不了它带来的概念负担，
    而且 pymysql 的原生 cursor 在「JSON 列直接塞 dict」这件事上更直白。

连接策略：每次操作开一个短连接、用完关闭。
    stream_answer 是同步生成器，FastAPI 把它丢进线程池；如果连接绑在
    app.state 上跨线程复用，几个并发就能把连接数打满或撞上「Commands out of sync」。
    本地库一次 TCP 握手 < 1ms，比排查连接泄漏便宜太多。
"""

from __future__ import annotations

import json
import os
from contextlib import contextmanager
from pathlib import Path

import pymysql

ROOT = Path(__file__).resolve().parents[2]
ENV = ROOT / ".env"


def load_env() -> None:
    """把 .env 灌进 os.environ（幂等，已有环境变量优先）——沿用 rewrite.py 的口径。"""
    if not ENV.exists():
        return
    for line in ENV.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip("'\""))


load_env()

HOST = os.environ.get("MYSQL_HOST", "127.0.0.1")
PORT = int(os.environ.get("MYSQL_PORT", "3306"))
USER = os.environ.get("MYSQL_USER", "root")
PASSWORD = os.environ.get("MYSQL_PASSWORD", "")
DATABASE = os.environ.get("MYSQL_DATABASE", "rag_kb")

SCHEMA = ROOT / "src" / "db" / "schema.sql"


def connect(with_db: bool = True):
    """开一个连接。with_db=False 用于建库前（此时 rag_kb 还不存在）。"""
    return pymysql.connect(
        host=HOST, port=PORT, user=USER, password=PASSWORD,
        database=DATABASE if with_db else None,
        charset="utf8mb4",
        autocommit=False,
        connect_timeout=5,
        cursorclass=pymysql.cursors.DictCursor,
    )


@contextmanager
def session():
    """短事务上下文：正常提交，异常回滚，连接一定关。"""
    conn = connect()
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def ping() -> dict:
    """健康检查：返回版本和库名，连不上抛异常让调用方决定怎么降级。"""
    conn = connect()
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT VERSION() AS v, DATABASE() AS db")
            return cur.fetchone()
    finally:
        conn.close()


def init_schema() -> dict:
    """建库 + 执行 schema.sql。重复执行安全（CREATE IF NOT EXISTS）。"""
    # 建库不能带 database 参数，否则库不存在时连接直接失败
    conn = connect(with_db=False)
    try:
        with conn.cursor() as cur:
            cur.execute(
                f"CREATE DATABASE IF NOT EXISTS `{DATABASE}` "
                "CHARACTER SET utf8mb4 COLLATE utf8mb4_0900_ai_ci"
            )
        conn.commit()
    finally:
        conn.close()

    if not SCHEMA.exists():
        raise FileNotFoundError(f"缺少建表脚本：{SCHEMA}")

    # 先逐行去掉注释，再按分号切段 —— 否则「-- 注释\nCREATE TABLE ...」
    # 会以 -- 开头被整段跳过，表悄悄少建一张，还不报错。
    lines = [ln for ln in SCHEMA.read_text(encoding="utf-8").splitlines()
             if not ln.strip().startswith("--")]
    conn = connect()
    try:
        with conn.cursor() as cur:
            for raw in "\n".join(lines).split(";"):
                sql = raw.strip()
                if sql:
                    # 逐段执行：pymysql 的 cursor.execute 不支持多语句
                    cur.execute(sql)
        conn.commit()
        with conn.cursor() as cur:
            cur.execute("SHOW TABLES")
            tables = [list(r.values())[0] for r in cur.fetchall()]
        return {"database": DATABASE, "tables": tables}
    finally:
        conn.close()


def jd(value) -> str:
    """把 dict/list 序列化成 JSON 字符串，塞进 MySQL 的 JSON 列。"""
    return json.dumps(value or [], ensure_ascii=False)
