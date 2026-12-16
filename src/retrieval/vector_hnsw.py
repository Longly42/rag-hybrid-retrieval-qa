"""HNSW 向量后端：替换 vector.py 里的暴力内积扫描，签名完全对齐。

动机
----
暴力内积是精确的，16,869 × 768 在 BLAS 上几毫秒就完；但这个规模每翻一档
（语料上十万、百万）扫描就是线性的，迟早要上 ANN。这里把 HNSW 图索引作为
可选后端接进来，用一个开关在「精确暴力」和「近似 HNSW」之间切换，召回–延迟
自己权衡，上层（RRF / 重排 / 生成）一行都不用改。

和 vector.VectorIndex 的关系
----------------------------
两者对外都暴露 ``search(query, k)`` 和 ``search_by_vector(vec, k)``，
返回 ``[(chunk_id, score)]``、score 是余弦相似度。差别只在打分器：

* 暴力：``scores = emb @ vec``，内积即余弦（向量已归一化）；
* HNSW：图搜索返回平方 L2 距离，用 ``cos = 1 - d²/2`` 换回余弦
  （仅对单位向量成立，bge 落盘时已 normalize）。

HNSW 索引本体
-------------
自研的内核在 ``E:\\workcode\\hnsw-ivfpq-vector-search``，这里只 import 它的
``vs`` 包。构建索引约 20 秒（16,869 条 M=16 efC=64），构建完落盘到
``data/index/hnsw_m16/``，之后每次启动用 mmap 毫秒级加载，不用重建。

召回实测（真实 bge 语料，100 条查询，相对暴力 Top-50）：
    ef=32  Recall@5 1.000 / Recall@50 0.940
    ef=64  Recall@5 1.000 / Recall@50 0.952
    ef=128 Recall@5 1.000 / Recall@50 0.983   ← 默认，召回代价 < 2%
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from . import vector as _vector

ROOT = Path(__file__).resolve().parents[2]
HNSW_HOME = ROOT / "data" / "index" / "hnsw_m16"

# 默认参数：M=16 是真实语料上的甜点（4 层 [16869, 1081, 68, 4]），
# ef=128 把 Recall@50 顶到 0.983，作为 RRF 深度 50 的召回够用。
M = 16
EF_CONSTRUCTION = 64
EF_SEARCH = 128


def _vs():
    """延迟 import：把自研 vs 包的加载成本推迟到真正构建 / 检索时。"""
    import sys

    vs_path = Path(r"E:\workcode\hnsw-ivfpq-vector-search\src")
    if str(vs_path) not in sys.path:
        sys.path.insert(0, str(vs_path))
    import vs.index as _vi

    return _vi.build_index, _vi.cosine_from_l2, _vi.load_index


def build_hnsw_index(emb: np.ndarray, out_dir: Path = HNSW_HOME,
                     M: int = M, ef_construction: int = EF_CONSTRUCTION,
                     ef_search: int = EF_SEARCH, seed: int = 42):
    """用真实语料构建 HNSW 索引并落盘，返回可检索的索引对象。"""
    build_index, _, _ = _vs()
    out_dir.mkdir(parents=True, exist_ok=True)
    index = build_index(
        "hnsw", emb,
        M=M, ef_construction=ef_construction, ef_search=ef_search, seed=seed,
    )
    index.save(out_dir)
    return index


def load_hnsw_index(emb: np.ndarray, ids: list[str], index_dir: Path = HNSW_HOME,
                    ef_search: int = EF_SEARCH):
    """加载已构建的 HNSW 索引；目录不存在则现场构建。

    返回 (HnswIndex, emb_ref)。emb 只在构建时用到（HNSW 自己存了一份向量）。
    """
    _, _, load_index = _vs()
    if not (index_dir / "meta.json").exists():
        return build_hnsw_index(emb, index_dir, ef_search=ef_search), emb
    return load_index(index_dir), emb


class HnswVectorIndex(_vector.VectorIndex):
    """HNSW 向量后端：继承 VectorIndex 的编码器与 chunk_id 对齐，替换打分器。

    用法与 VectorIndex 完全一致：

        vi = HnswVectorIndex.load()          # 懒加载：首次 search 才建 / 载索引
        hits = vi.search(query, k=5)         # -> [(chunk_id, cosine_score)]
    """

    def __init__(self, emb: np.ndarray, ids: list[str], model_name: str,
                 device: str | None = None,
                 ef_search: int = EF_SEARCH, index_dir: Path = HNSW_HOME):
        super().__init__(emb, ids, model_name, device)
        self.ef_search = ef_search
        self.index_dir = index_dir
        self._index = None

    def _ensure_index(self):
        if self._index is None:
            # HNSW 的向量在构建时已落进自己的目录，这里把 mmap 的 emb 完整读一次
            # 只发生在「索引目录还没建」的首次构建；之后都走 mmap 加载，不碰 emb。
            emb = np.asarray(self.emb, dtype=np.float32)
            self._index, _ = load_hnsw_index(
                emb, self.ids, self.index_dir, ef_search=self.ef_search
            )
            self._index.ef_search = self.ef_search
        return self._index

    def search_by_vector(self, vec: np.ndarray, k: int = 5) -> list[tuple[str, float]]:
        index = self._ensure_index()
        _, cosine_from_l2, _ = _vs()
        q = np.asarray(vec, dtype=np.float32).reshape(1, -1)
        dists, rows = index.search(q, k=k)
        cos = cosine_from_l2(dists[0])
        return [(self.ids[int(i)], float(s)) for i, s in zip(rows[0], cos)]
