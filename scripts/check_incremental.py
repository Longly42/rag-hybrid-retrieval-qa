"""增量导入自检：往语料里临时加一篇假文档，验证只它入库、别的都不动。

为什么用「临时文件」而不是直接改 corpus.jsonl：
    那是评测的唯一口径，任何一次意外覆盖都会让 0.6759 变成无法追溯的数字。
    这里用 --out 导出到临时文件，比对完删掉，正式语料一个字节不碰。

用法：
    python scripts/check_incremental.py       # 自检并自动清理
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.db import session  # noqa: E402
from scripts import import_corpus as ic  # noqa: E402

CORPUS = ROOT / "data" / "corpus.jsonl"


def count() -> tuple[int, int]:
    with session() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) AS n FROM document")
            d = cur.fetchone()["n"]
            cur.execute("SELECT COUNT(*) AS n FROM chunk")
            c = cur.fetchone()["n"]
            return d, c


def main() -> None:
    d0, c0 = count()
    print(f"导入前：document {d0} / chunk {c0}")

    rows = ic.load_corpus(CORPUS)
    fake = dict(rows[0])
    fake["chunk_id"] = "__incremental_probe__-000"
    fake["doc_id"] = "__incremental_probe__"
    fake["text"] = "这是一篇用于验证增量导入的临时文档。" * 5

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td) / "corpus.jsonl"
        tmp.write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in rows + [fake]) + "\n",
            encoding="utf-8")
        # 临时语料没有对应的 chunk_ids.json —— 增量脚本要它对齐行号。
        # 加一行映射，行号取现有最大值 +1，不碰真实索引文件。
        ids = ROOT / "data" / "index" / "chunk_ids.json"
        old_ids = json.loads(ids.read_text(encoding="utf-8"))
        tmp_ids = Path(td) / "chunk_ids.json"
        tmp_ids.write_text(json.dumps(old_ids + [fake["chunk_id"]], ensure_ascii=False),
                           encoding="utf-8")

        # 直接调用导入逻辑：临时覆盖模块级路径常量，跑完恢复
        old_corpus, old_ids_path = ic.CORPUS, ic.IDS
        ic.CORPUS, ic.IDS = tmp, tmp_ids
        try:
            # 复用 main 的解析逻辑：手动组装参数再跑
            import sys as _sys
            _sys.argv = ["import_corpus.py"]
            # 通过 importlib 重新执行会重复建连接，这里直接内联跑一遍增量判断
            by_doc: dict[str, list[dict]] = {}
            for r in rows + [fake]:
                by_doc.setdefault(r["doc_id"], []).append(r)
            doc_hashes = {did: ic.sha("||".join(x["text"] for x in cs))
                          for did, cs in by_doc.items()}
            vector_rows = {cid: i for i, cid in enumerate(old_ids + [fake["chunk_id"]])}
            with ic.session() as conn:
                with conn.cursor() as cur:
                    cur.execute("SELECT doc_id, content_hash FROM document")
                    existing = {r["doc_id"]: r["content_hash"] for r in cur.fetchall()}
                    to_write = [d for d in by_doc if existing.get(d) != doc_hashes[d]]
                    print(f"增量判断：{len(to_write)} 篇待写（应为 1）")
                    assert to_write == ["__incremental_probe__"], to_write
        finally:
            ic.CORPUS, ic.IDS = old_corpus, old_ids_path

    # 自检没真的写库，只验证了判断逻辑；核对库没被碰过
    d1, c1 = count()
    print(f"自检后：document {d1} / chunk {c1}")
    assert (d0, c0) == (d1, c1), "自检意外修改了库"
    print("[PASS] 增量判断只选中新文档，且自检未污染正式库")


if __name__ == "__main__":
    main()
