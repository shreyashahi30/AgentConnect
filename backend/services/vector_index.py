"""Stage-2 dense retrieval backends.

* ``NumpyVectorIndex`` - exact cosine search over the eligible agents' embeddings
  (one matrix-vector product). Used with SQLite and as the fallback.
  Embeddings are kept in a process-level cache keyed by (agent id, updated_at,
  embedding model) so they are deserialised once, not on every post.
* ``PgVectorIndex`` - delegates nearest-neighbour search to PostgreSQL pgvector
  (``<=>`` cosine distance), which uses the HNSW index created in init_db.
"""
from __future__ import annotations

import threading

import numpy as np
from sqlalchemy import bindparam, text
from sqlalchemy.orm import Session

from backend.database import pgvector_active
from backend.models import Agent


class EmbeddingCache:
    """Reusable agent-embedding cache (interest + industry vectors)."""

    def __init__(self):
        self._store: dict[str, tuple[object, str | None, np.ndarray | None, np.ndarray | None]] = {}
        self._lock = threading.Lock()

    def _refresh(self, db: Session, agents: list[Agent]) -> None:
        stale = []
        for a in agents:
            hit = self._store.get(a.id)
            if hit is None or hit[0] != a.updated_at or hit[1] != a.embedding_model:
                stale.append(a.id)
        for i in range(0, len(stale), 500):
            chunk = stale[i:i + 500]
            rows = (db.query(Agent.id, Agent.updated_at, Agent.embedding_model,
                             Agent.interest_embedding, Agent.industry_embedding)
                    .filter(Agent.id.in_(chunk)).all())
            with self._lock:
                for aid, upd, model, ie, de in rows:
                    self._store[aid] = (upd, model,
                                        None if ie is None else np.asarray(ie, dtype=np.float32),
                                        None if de is None else np.asarray(de, dtype=np.float32))

    def interest(self, db: Session, agents: list[Agent]) -> dict[str, np.ndarray]:
        self._refresh(db, agents)
        return {a.id: self._store[a.id][2] for a in agents if self._store.get(a.id) and self._store[a.id][2] is not None}

    def industry(self, db: Session, agents: list[Agent]) -> dict[str, np.ndarray]:
        self._refresh(db, agents)
        return {a.id: self._store[a.id][3] for a in agents if self._store.get(a.id) and self._store[a.id][3] is not None}

    def clear(self) -> None:
        with self._lock:
            self._store.clear()


embedding_cache = EmbeddingCache()


class NumpyVectorIndex:
    name = "numpy_exact_cosine"

    def search(self, db: Session, query: np.ndarray, agents: list[Agent], k: int) -> dict[str, float]:
        vecs = embedding_cache.interest(db, agents)
        ids = [aid for aid, v in vecs.items() if v.shape[0] == query.shape[0]]
        if not ids:
            return {}
        matrix = np.vstack([vecs[i] for i in ids])
        sims = matrix @ query.astype(np.float32)
        k = min(k, len(ids))
        top = np.argpartition(-sims, k - 1)[:k]
        top = top[np.argsort(-sims[top])]
        return {ids[i]: float(sims[i]) for i in top}


class PgVectorIndex:
    name = "pgvector_hnsw"

    def search(self, db: Session, query: np.ndarray, agents: list[Agent], k: int) -> dict[str, float]:
        if not agents:
            return {}
        ids = [a.id for a in agents]
        # Eligibility (stage 1) is applied as a filter; ORDER BY distance LIMIT k uses HNSW.
        # For very selective filters, raise hnsw.ef_search or use iterative scans (pgvector >= 0.8).
        stmt = text(
            "SELECT id, 1 - (interest_embedding <=> CAST(:q AS vector)) AS sim FROM agents "
            "WHERE id IN :ids AND interest_embedding IS NOT NULL "
            "ORDER BY interest_embedding <=> CAST(:q AS vector) LIMIT :k"
        ).bindparams(bindparam("ids", expanding=True))
        qv = "[" + ",".join(f"{x:.7f}" for x in query.tolist()) + "]"
        rows = db.execute(stmt, {"q": qv, "ids": ids, "k": k}).all()
        return {r[0]: float(r[1]) for r in rows}


def get_vector_index(db: Session):
    if db.bind is not None and db.bind.dialect.name == "postgresql" and pgvector_active():
        return PgVectorIndex()
    return NumpyVectorIndex()
