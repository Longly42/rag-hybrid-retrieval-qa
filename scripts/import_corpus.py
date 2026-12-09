"""把 corpus.jsonl 导入 MySQL（document + chunk），并回填 vector_row。

用法：
    python scripts/import_corpus.py            # 增量：只写新文档 / 变了 chunks 的文档
    python scripts/import_corpus.py --rebuild  # 全量重导（先清空两张表）
    python scripts/import_corpus.py --verify   # 只校验库里数据与文件一致

为什么 vector_row 从 chunk_ids.json 读，而不是按导入顺序现编：
    embeddings.npy 的行序是检索的唯一真相。如果我们自己按 doc_id 排序重新编号，
    向量和文本就错位了 —— 而且错得很隐蔽，答案照样通顺，引用指向隔壁段。
    所以行号必须照抄 chunk_ids.json，导入后还会逐条校验。

为什么按 document 的 content_hash 判断增量，而不是逐 chunk：
    chunk 是切分算法的产物，单块变化往往意味着整篇重切、序号全变。
    以文档为单位判断，既不会漏，也不会出现「doc 说 12 块、库里 11 块」的半截状态。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.db import jd, session  # noqa: E402

CORPUS = ROOT / "data" / "corpus.jsonl"
IDS = ROOT / "data" / "index" / "chunk_ids.json"
BATCH = 500


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_corpus(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as f:
        for ln in f:
            ln = ln.strip()
            if ln:
                rows.append(json.loads(ln))
    return rows


def load_rows_from_db() -> list[dict]:
    with session() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT chunk_id, doc_id, text FROM chunk ORDER BY vector_row")
            return cur.fetchall()


def verify(rows: list[dict], vector_rows: dict[str, int]) -> bool:
    """从库里重新读一遍，逐条比对 —— 不验内存里的对象。"""
    db_rows = load_rows_from_db()
    ok = True

    def check(cond: bool, msg: str) -> None:
        nonlocal ok
        print(("  [PASS] " if cond else "  [FAIL] ") + msg)
        ok = ok and cond

    check(len(rows) == len(db_rows), f"行数：文件 {len(rows)} / 库 {len(db_rows)}")
    by_id = {r["chunk_id"]: r for r in rows}
    db_by_id = {r["chunk_id"]: r for r in db_rows}
    check(set(by_id) == set(db_by_id), "chunk_id 集合一致")
    mismatches = [cid for cid in by_id if cid in db_by_id
                  and by_id[cid]["text"] != db_by_id[cid]["text"]]
    check(not mismatches, f"正文逐条一致（不一致 {len(mismatches)} 条）")
    # vector_row 在写入时已按 chunk_ids.json 落库；这里按 vector_row 排序读出，
    # 再比对顺序，就能间接验出所有行号都对。
    order_ok = [r["chunk_id"] for r in db_rows] == [r["chunk_id"] for r in rows]
    check(order_ok, "库内 vector_row 顺序与 corpus 文件顺序一致")
    return ok


def main() -> None:
    ap = argparse.ArgumentParser(description="导入 corpus.jsonl 到 MySQL")
    ap.add_argument("--rebuild", action="store_true", help="清空 document/chunk 后全量重导")
    ap.add_argument("--verify", action="store_true", help="只校验，不写库")
    args = ap.parse_args()

    if not CORPUS.exists():
        sys.exit(f"语料不存在：{CORPUS}")
    if not IDS.exists():
        sys.exit(f"缺少 chunk_ids.json：{IDS}\n行号是这个脚本的对齐锚点，不能没有。")

    rows = load_corpus(CORPUS)
    ids = json.loads(IDS.read_text(encoding="utf-8"))
    if len(ids) != len(rows):
        sys.exit(f"chunk_ids.json 有 {len(ids)} 条，corpus 有 {len(rows)} 条 —— 先修对齐。")
    vector_rows = {cid: i for i, cid in enumerate(ids)}
    if len(vector_rows) != len(ids):
        sys.exit("chunk_id 有重复，行号映射不唯一，拒绝导入。")

    print(f"语料 {len(rows)} chunk / {len({r['doc_id'] for r in rows})} 篇文档")

    if args.verify:
        sys.exit(0 if verify(rows, vector_rows) else 1)

    # 按 doc_id 分组，并给每篇算一个「所有 chunk 正文拼起来」的 hash
    by_doc: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_doc[r["doc_id"]].append(r)
    doc_hashes = {
        did: sha("||".join(x["text"] for x in chunks))
        for did, chunks in by_doc.items()
    }

    with session() as conn:
        with conn.cursor() as cur:
            if args.rebuild:
                cur.execute("DELETE FROM chunk")
                cur.execute("DELETE FROM document")
                print("已清空 document / chunk")

            cur.execute("SELECT doc_id, content_hash FROM document")
            existing = {r["doc_id"]: r["content_hash"] for r in cur.fetchall()}

            unchanged = [d for d, h in doc_hashes.items()
                         if existing.get(d) == h]
            to_write = [d for d in by_doc if d not in unchanged]
            # 旧文档在库里但不在新语料里了：连带它的 chunk 一起删
            stale = [d for d in existing if d not in by_doc]
            for d in stale:
                cur.execute("DELETE FROM document WHERE doc_id=%s", (d,))

            print(f"增量：{len(unchanged)} 篇跳过 / {len(to_write)} 篇写入 / "
                  f"{len(stale)} 篇下线")

            # 先删要重写的文档的旧 chunk，避免 chunk_id 变了留下孤儿
            for did in to_write:
                cur.execute("DELETE FROM chunk WHERE doc_id=%s", (did,))

            doc_buf, chunk_buf = [], []
            for did in to_write:
                chunks = by_doc[did]
                first = chunks[0]
                doc_buf.append((
                    did, first.get("site", ""), first.get("url", ""),
                    first.get("page_title", ""), first.get("version", ""),
                    first.get("format", "html"),
                    first.get("source_file", ""), first.get("source_path", ""),
                    first.get("section", ""), int(bool(first.get("site_known", True))),
                    doc_hashes[did], len(chunks),
                ))
                for r in chunks:
                    cid = r["chunk_id"]
                    if cid not in vector_rows:
                        sys.exit(f"chunk_id 不在 chunk_ids.json 里：{cid}")
                    chunk_buf.append((
                        cid, did, vector_rows[cid], r.get("title_path", ""),
                        r["text"], sha(r["text"]), r.get("char_len", 0),
                        int(bool(r.get("has_code"))), vector_rows[cid],
                    ))

            # 分批插入：一次性 16869 行带 MEDIUMTEXT，包体过大且锁时间长
            def batched(buf: list[tuple], sql: str, label: str) -> None:
                for i in range(0, len(buf), BATCH):
                    cur.executemany(sql, buf[i:i + BATCH])
                print(f"  {label} {len(buf)} 行")

            batched(doc_buf, """INSERT INTO document
                (doc_id, site, url, page_title, version, format,
                 source_file, source_path, section, site_known,
                 content_hash, chunk_count)
                VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
                ON DUPLICATE KEY UPDATE site=VALUES(site), url=VALUES(url),
                    page_title=VALUES(page_title), version=VALUES(version),
                    format=VALUES(format), source_file=VALUES(source_file),
                    source_path=VALUES(source_path), section=VALUES(section),
                    site_known=VALUES(site_known),
                    content_hash=VALUES(content_hash),
                    chunk_count=VALUES(chunk_count), status=1""", "document")

            batched(chunk_buf, """INSERT INTO chunk
                (chunk_id, doc_id, ord, title_path, text, text_hash, char_len, has_code, vector_row)
                VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s)""", "chunk")

    print("\n导入完成，开始校验：")
    if not verify(rows, vector_rows):
        sys.exit("库与文件不一致，导入失败。")


if __name__ == "__main__":
    main()
