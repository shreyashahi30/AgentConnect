"""Database engine, session factory and a portable embedding column type.

SQLite (default): embeddings are stored as JSON text and searched in memory with
numpy (exact cosine). PostgreSQL + pgvector: embeddings use the native ``vector``
type and an HNSW index (created in ``init_db``).
"""
from __future__ import annotations

import json
import logging
from collections.abc import Generator

from sqlalchemy import create_engine, event, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker
from sqlalchemy.types import Text, TypeDecorator

from backend.config import get_settings

logger = logging.getLogger(__name__)

try:  # optional dependency
    from pgvector.sqlalchemy import Vector as PgVector  # type: ignore
except Exception:  # pragma: no cover - optional
    PgVector = None


class Base(DeclarativeBase):
    pass


_PGVECTOR_ACTIVE = False  # set by init_db when the extension is available


def pgvector_active() -> bool:
    return _PGVECTOR_ACTIVE


class EmbeddingType(TypeDecorator):
    """List[float] stored as pgvector ``vector`` when available, JSON text otherwise."""

    impl = Text
    cache_ok = True

    def __init__(self, dim: int | None = None, **kw):
        super().__init__(**kw)
        self.dim = dim

    def load_dialect_impl(self, dialect):
        if dialect.name == "postgresql" and PgVector is not None and _PGVECTOR_ACTIVE:
            return dialect.type_descriptor(PgVector(self.dim))
        return dialect.type_descriptor(Text())

    def process_bind_param(self, value, dialect):
        if value is None:
            return None
        values = [float(v) for v in value]
        if dialect.name == "postgresql" and PgVector is not None and _PGVECTOR_ACTIVE:
            return values
        return json.dumps(values)

    def process_result_value(self, value, dialect):
        if value is None:
            return None
        if isinstance(value, str):
            return json.loads(value)
        return [float(v) for v in value]


_engine: Engine | None = None
_SessionLocal: sessionmaker | None = None


def _make_engine(url: str) -> Engine:
    if url.startswith("sqlite"):
        eng = create_engine(url, connect_args={"check_same_thread": False, "timeout": 30})

        @event.listens_for(eng, "connect")
        def _sqlite_pragmas(dbapi_conn, _):  # pragma: no cover - trivial
            cur = dbapi_conn.cursor()
            cur.execute("PRAGMA foreign_keys=ON")
            cur.execute("PRAGMA journal_mode=WAL")
            cur.execute("PRAGMA busy_timeout=30000")
            cur.close()

        return eng
    return create_engine(url, pool_pre_ping=True, pool_size=10, max_overflow=20)


def get_engine() -> Engine:
    global _engine, _SessionLocal
    if _engine is None:
        _engine = _make_engine(get_settings().database_url)
        _SessionLocal = sessionmaker(bind=_engine, autoflush=False, expire_on_commit=False)
    return _engine


def SessionLocal() -> Session:  # noqa: N802 - factory used like a class
    get_engine()
    assert _SessionLocal is not None
    return _SessionLocal()


def reset_engine() -> None:
    """Dispose the engine (used by tests when DATABASE_URL changes)."""
    global _engine, _SessionLocal, _PGVECTOR_ACTIVE
    if _engine is not None:
        _engine.dispose()
    _engine = None
    _SessionLocal = None
    _PGVECTOR_ACTIVE = False


def get_db() -> Generator[Session, None, None]:
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def init_db() -> dict:
    """Create tables (and pgvector extension + HNSW index on Postgres). Idempotent."""
    global _PGVECTOR_ACTIVE
    from backend import models  # noqa: F401 - register models

    engine = get_engine()
    info = {"dialect": engine.dialect.name, "pgvector": False, "hnsw_index": False}
    if engine.dialect.name == "postgresql" and PgVector is not None:
        try:
            with engine.begin() as conn:
                conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
            _PGVECTOR_ACTIVE = True
            info["pgvector"] = True
        except Exception as exc:  # extension not installed on the server
            logger.warning("pgvector unavailable (%s); storing embeddings as JSON text", exc)
    Base.metadata.create_all(engine)
    if _PGVECTOR_ACTIVE:
        try:
            with engine.begin() as conn:
                conn.execute(text(
                    "CREATE INDEX IF NOT EXISTS ix_agents_interest_hnsw ON agents "
                    "USING hnsw (interest_embedding vector_cosine_ops)"
                ))
            info["hnsw_index"] = True
        except Exception as exc:
            logger.warning("Could not create HNSW index: %s", exc)
    return info
