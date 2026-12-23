"""语义检索(F3.1):基于 embedding 检索与当前对话最相关的档案条目。

机制:
- 使用 DashScope text-embedding-v3 (1024 维) 做 embedding;
- 向量存储于 SQLite BLOB 列,启动时加载到内存(numpy 数组);
- 每轮对话时用余弦相似度检索 Top-K 条;
- embedding API 不可用时降级为 recency-only。
"""
import logging
import os
import struct
import threading
from typing import List

import numpy as np
from openai import OpenAI

from assistant.config import (
    ASSOCIATIVE_NEIGHBORS,
    SEMANTIC_MIN_SCORE,
    SEMANTIC_TOP_K,
)
from assistant.storage.db import Database

log = logging.getLogger("retrieval")

EMBEDDING_MODEL = "text-embedding-v3"
EMBEDDING_DIM = 1024
# embedding 不在 Token Plan 模型列表里,固定走按量端点,不随主 LLM 迁移
EMBEDDING_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
DEFAULT_TOP_K = SEMANTIC_TOP_K


def _pack_embedding(vec: np.ndarray) -> bytes:
    """numpy float32 数组 → BLOB。"""
    return struct.pack(f"{len(vec)}f", *vec.astype(np.float32))


def _unpack_embedding(blob: bytes) -> np.ndarray:
    """BLOB → numpy float32 数组。"""
    n = len(blob) // 4
    return np.array(struct.unpack(f"{n}f", blob), dtype=np.float32)


class MemoryRetriever:
    """档案语义检索器。"""

    def __init__(self, db: Database):
        self.db = db
        self._embed_client = OpenAI(
            base_url=EMBEDDING_BASE_URL,
            api_key=os.getenv("DASHSCOPE_API_KEY", ""),
        )
        self._lock = threading.Lock()
        # 内存中的向量索引: embedding_matrix (N×1024), memory_ids (N,)
        self._embeddings: np.ndarray | None = None
        self._memory_ids: np.ndarray | None = None
        self._ready = False
        self._load_index()

    # ---------- 初始化 ----------

    def _load_index(self):
        """从 DB 加载已有 embedding 到内存。"""
        rows = self.db.query(
            "SELECT e.memory_id, e.embedding FROM memory_embeddings e"
            " INNER JOIN memories m ON m.id = e.memory_id AND m.status = 'active'"
        )
        if not rows:
            self._embeddings = np.empty((0, EMBEDDING_DIM), dtype=np.float32)
            self._memory_ids = np.array([], dtype=np.int64)
            self._ready = True
            return
        vecs = [_unpack_embedding(r["embedding"]) for r in rows]
        self._embeddings = np.stack(vecs).astype(np.float32)
        self._memory_ids = np.array([r["memory_id"] for r in rows], dtype=np.int64)
        self._ready = True
        log.info("语义检索索引已加载:%d 条档案", len(self._memory_ids))

    # ---------- Embedding 生成 ----------

    def _embed(self, text: str) -> np.ndarray | None:
        """调用 DashScope embedding API,返回归一化向量。"""
        try:
            resp = self._embed_client.embeddings.create(
                model=EMBEDDING_MODEL,
                input=text,
                encoding_format="float",
            )
            vec = np.array(resp.data[0].embedding, dtype=np.float32)
            # 归一化,方便余弦相似度用点积计算
            norm = np.linalg.norm(vec)
            if norm > 0:
                vec /= norm
            return vec
        except Exception:
            log.exception("Embedding 生成失败")
            return None

    def embed_memory(self, memory_id: int, content: str) -> bool:
        """为单条档案生成并存储 embedding。已有则跳过。"""
        rows = self.db.query(
            "SELECT embedding FROM memory_embeddings WHERE memory_id = ?",
            (memory_id,),
        )
        if rows:
            return True  # 已有,跳过
        vec = self._embed(content)
        if vec is None:
            return False
        blob = _pack_embedding(vec)
        self.db.execute(
            "INSERT OR REPLACE INTO memory_embeddings(memory_id, embedding) VALUES(?,?)",
            (memory_id, blob),
        )
        with self._lock:
            if self._embeddings is not None and self._memory_ids is not None:
                self._embeddings = np.vstack([self._embeddings, vec])
                self._memory_ids = np.append(self._memory_ids, memory_id)
        return True

    def embed_all_pending(self) -> int:
        """为所有尚未建 embedding 的 active 档案批量生成。返回新增数量。"""
        rows = self.db.query(
            "SELECT m.id, m.content FROM memories m"
            " LEFT JOIN memory_embeddings e ON e.memory_id = m.id"
            " WHERE m.status = 'active' AND e.memory_id IS NULL"
        )
        count = 0
        for row in rows:
            if self.embed_memory(row["id"], row["content"]):
                count += 1
        if count:
            log.info("已为 %d 条档案建立 embedding", count)
        return count

    # ---------- 检索 ----------

    def search(
        self,
        query: str,
        top_k: int = DEFAULT_TOP_K,
        min_score: float = SEMANTIC_MIN_SCORE,
    ) -> List[dict]:
        """语义检索:返回与 query 相关性 ≥ min_score 的 Top-K 条档案。

        宽阈值策略(min_score 默认很低):召回放宽、采用收严,
        是否真正使用由回复模型自行判断。
        """
        if not self._ready or self._embeddings is None or len(self._embeddings) == 0:
            return []

        query_vec = self._embed(query)
        if query_vec is None:
            return []

        query_vec = query_vec.reshape(1, -1)
        # 余弦相似度 = 点积(已归一化)
        scores = (self._embeddings @ query_vec.T).flatten()
        top_k = min(top_k, len(scores))
        if top_k == 0:
            return []

        # Top-K 索引(按分数降序)
        indices = np.argpartition(-scores, top_k - 1)[:top_k]
        indices = indices[np.argsort(-scores[indices])]
        indices = [i for i in indices if scores[i] >= min_score]
        if not indices:
            return []

        result_ids = self._memory_ids[np.array(indices)].tolist()
        result_scores = scores[np.array(indices)].tolist()
        return self._fetch_rows(result_ids, result_scores)

    def search_subset(
        self,
        query: str,
        ids: set,
        top_k: int = DEFAULT_TOP_K,
        min_score: float = SEMANTIC_MIN_SCORE,
    ) -> List[dict]:
        """在指定的档案 id 子集内做语义检索(相册等专用索引用)。

        跟 search 同一套向量,只是把打分范围限制在子集里:照片这类少量专用
        条目如果丢进全库一起排序,很容易被海量常规记忆挤出 Top-K。
        """
        if (
            not ids
            or not self._ready
            or self._embeddings is None
            or len(self._embeddings) == 0
        ):
            return []
        query_vec = self._embed(query)
        if query_vec is None:
            return []
        mask = np.isin(self._memory_ids, list(ids))
        available = int(mask.sum())
        if available == 0:
            return []
        scores = (self._embeddings @ query_vec.reshape(1, -1).T).flatten()
        # 子集外的条目打到 -1,既进不了 Top-K也过不了 min_score
        scores = np.where(mask, scores, -1.0)
        top_k = min(top_k, available)
        indices = np.argpartition(-scores, top_k - 1)[:top_k]
        indices = indices[np.argsort(-scores[indices])]
        indices = [i for i in indices if scores[i] >= min_score]
        if not indices:
            return []
        picked = np.array(indices)
        return self._fetch_rows(
            self._memory_ids[picked].tolist(), scores[picked].tolist()
        )

    def search_associative(
        self,
        query: str,
        top_k: int = DEFAULT_TOP_K,
        min_score: float = SEMANTIC_MIN_SCORE,
        neighbors: int = ASSOCIATIVE_NEIGHBORS,
    ) -> List[dict]:
        """语义检索 + 一跳联想扩散(仿人脑联想回忆)。

        命中的记忆作为"点亮点",再取它们在向量空间里的近邻,
        模拟"一件事想起另一件事"。联想条目带 _via='associative' 标记。
        """
        seeds = self.search(query, top_k=top_k, min_score=min_score)
        if not seeds or neighbors <= 0 or self._embeddings is None:
            return seeds

        seed_ids = {s["id"] for s in seeds}
        # 定位种子向量在索引中的行号
        positions = []
        for mid in seed_ids:
            pos = np.where(self._memory_ids == mid)[0]
            if len(pos):
                positions.append(int(pos[0]))
        if not positions:
            return seeds

        seed_mat = self._embeddings[positions]  # (S, D)
        best = (seed_mat @ self._embeddings.T).max(axis=0)  # 每点到最近种子的相似度
        order = np.argsort(-best)
        extra_ids, extra_scores = [], []
        for idx in order:
            if best[idx] < min_score:
                break
            mid = int(self._memory_ids[idx])
            if mid in seed_ids:
                continue
            extra_ids.append(mid)
            extra_scores.append(float(best[idx]))
            if len(extra_ids) >= neighbors:
                break
        if not extra_ids:
            return seeds

        extras = self._fetch_rows(extra_ids, extra_scores)
        for row in extras:
            row["_via"] = "associative"
        return seeds + extras

    def _fetch_rows(
        self, memory_ids: List[int], scores: List[float]
    ) -> List[dict]:
        """按 id 查出完整档案条目,附带相似度分数;已判无效的方案卡不召回。"""
        if not memory_ids:
            return []
        placeholders = ",".join("?" for _ in memory_ids)
        rows = self.db.query(
            f"SELECT * FROM memories WHERE id IN ({placeholders})"
            " AND NOT (dimension='solution' AND sol_status='failed')",
            tuple(memory_ids),
        )
        row_map = {r["id"]: r for r in rows}

        results = []
        for mid, score in zip(memory_ids, scores):
            row = row_map.get(mid)
            if row:
                row["_score"] = round(float(score), 3)
                results.append(row)
        return results

    # ---------- 降级 ----------

    def fallback_recent(self, limit: int = 15) -> List[dict]:
        """降级方案:按时间取最近 N 条。"""
        return self.db.query(
            "SELECT * FROM memories WHERE status='active' ORDER BY id DESC LIMIT ?",
            (limit,),
        )

    def ready(self) -> bool:
        return self._ready