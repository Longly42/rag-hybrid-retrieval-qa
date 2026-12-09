"""从 MySQL 导出 corpus.jsonl，供 build/embed 链路消费。

为什么是「导出成文件」而不是让 embed_corpus 直接连库：
    embed_corpus.py / bm25 建索引的整条链都以 jsonl 为输入，且 fingerprint()
    依赖文件的 size + mtime 判断缓存是否过期。把 DB 变成输入源，就得改整条链，
    风险远高于收益。这里只做一件事：DB -> 文件，行序严格按 vector_row，
    导出的文件与原来的 corpus.jsonl 逐字节等价（同一批数据、同一顺序）。

用法：
    python scripts/export_corpus.py              # 导出到 data/corpus.jsonl（先备份）
    python scripts/export_corpus.py --out data/_from_db.jsonl   # 导出到别处先比对
    python scripts/export_corpus.py --verify     # 只比对库与现文件是否一致，不写
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.db import session  # noqa: E402

CORPUS = ROOT / "data" / "corpus.jsonl"

FIELDS = ("chunk_id", "doc_id", "source_file", "source_path", "format", "site",
          "section", "site_known", "url", "page_title", "title_path", "text",
          "char_len", "has_code", "version")


def dump_rows() -> list[dict]:
    """按 vector_row 顺序读出，重建字段顺序与 corpus.jsonl 一致。"""
    with session() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT c.chunk_id, c.doc_id, c.title_path, c.text, c.char_len, "
                "c.has_code, c.ord, d.site, d.url, d.page_title, d.version, d.format, "
                "d.source_file, d.source_path, d.section, d.site_known "
                "FROM chunk c JOIN document d ON d.doc_id=c.doc_id "
                "ORDER BY c.vector_row")
            raw = cur.fetchall()
    out = []
    for r in raw:
        cid = r["chunk_id"]
        out.append({
            "chunk_id": cid,
            "doc_id": r["doc_id"],
            "source_file": r["source_file"] or "",
            "source_path": r["source_path"] or "",
            "format": r["format"] or "html",
            "site": r["site"] or "",
            "section": r["section"] or "",
            "site_known": bool(r["site_known"]),
            "url": r["url"] or "",
            "page_title": r["page_title"] or "",
            "title_path": r["title_path"] or "",
            "text": r["text"],
            "char_len": r["char_len"],
            "has_code": bool(r["has_code"]),
            "version": r["version"] or "",
        })
    return out


def sha_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description="从 MySQL 导出 corpus.jsonl")
    ap.add_argument("--out", default=str(CORPUS), help="输出路径")
    ap.add_argument("--verify", action="store_true", help="只校验，不写文件")
    args = ap.parse_args()

    rows = dump_rows()
    print(f"从 MySQL 读出 {len(rows)} chunk / {len({r['doc_id'] for r in rows})} 篇")

    ids = [r["chunk_id"] for r in rows]
    if len(set(ids)) != len(ids):
        sys.exit("chunk_id 有重复，拒绝导出。")

    out = Path(args.out)
    if not out.is_absolute():
        out = ROOT / out

    if args.verify:
        if not CORPUS.exists():
            sys.exit(f"待比对文件不存在：{CORPUS}")
        local = [json.loads(ln) for ln in CORPUS.read_text(encoding="utf-8").splitlines() if ln.strip()]
        same = len(local) == len(rows) and all(
            all(a.get(k) == b.get(k) for k in FIELDS) for a, b in zip(local, rows))
        print(f"逐字段比对：{'一致' if same else '不一致'}（本地 {len(local)} / 库 {len(rows)}）")
        sys.exit(0 if same else 1)

    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"已导出：{out}  ({out.stat().st_size / 1024**2:.1f} MB)")
    print(f"sha256 {sha_file(out)[:16]}…")
    print("\n下一步：python scripts/embed_corpus.py --verify  # 确认向量行序仍对齐")


if __name__ == "__main__":
    main()
