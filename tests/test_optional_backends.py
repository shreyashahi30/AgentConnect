"""Optional backends. These tests SKIP (they do not pass silently) when the dependency is missing."""
import os

import pytest

from tests.conftest import publish, register


def test_redis_streams_event_bus_roundtrip():
    fakeredis = pytest.importorskip("fakeredis")
    from backend.events import RedisStreamsEventBus
    bus = RedisStreamsEventBus("redis://unused", "test:events", client=fakeredis.FakeRedis(decode_responses=True))
    seen = []
    bus.subscribe("post.published", lambda t, p: seen.append(p))
    bus.publish("post.published", {"post_id": "p1"})
    bus.publish("post.published", {"post_id": "p2"})
    assert bus.consume("w1", once=True, block_ms=10) == 2
    assert [p["post_id"] for p in seen] == ["p1", "p2"]
    assert bus.consume("w1", once=True, block_ms=10) == 0  # acked: not redelivered


def _st_model_available() -> bool:
    try:
        from sentence_transformers import SentenceTransformer
        SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")
        return True
    except Exception:
        return False


@pytest.mark.semantic
def test_sentence_transformer_ranking():
    """Requires the MiniLM model (downloads ~90 MB on first run). Checks ranking, not absolute scores."""
    if os.environ.get("RUN_SEMANTIC_TESTS") != "1" or not _st_model_available():
        pytest.skip("set RUN_SEMANTIC_TESTS=1 with sentence-transformers + model available")
    from backend.services.embedding_service import EmbeddingService, SentenceTransformerBackend
    svc = EmbeddingService(SentenceTransformerBackend("sentence-transformers/all-MiniLM-L6-v2"))
    post = svc.embed("Swiggy is offering 5% off all food deliveries during Diwali.")
    phonepe = svc.embed("Interested in e-commerce promotions, food delivery festive discounts, card payment "
                        "partnerships and merchant cashback opportunities.")
    bajaj = svc.embed("Interested in two-wheeler demand, vehicle financing schemes, electric vehicle batteries "
                      "and dealer network expansion.")
    assert float(post @ phonepe) > float(post @ bajaj)


@pytest.mark.postgres
def test_routing_on_postgres(monkeypatch):
    url = os.environ.get("TEST_POSTGRES_URL")
    if not url:
        pytest.skip("set TEST_POSTGRES_URL=postgresql+psycopg://... to run against PostgreSQL")
    from fastapi.testclient import TestClient
    from sqlalchemy import text
    from backend import database
    from backend.config import get_settings
    from backend.events import InlineEventBus, set_event_bus
    from backend.services import embedding_service, reranking_service
    from backend.services.llm_service import DisabledProvider, set_llm_provider
    monkeypatch.setenv("DATABASE_URL", url)
    get_settings.cache_clear()
    database.reset_engine()
    embedding_service.reset_embedding_service()
    reranking_service.reset_reranker_cache()
    set_event_bus(InlineEventBus())
    set_llm_provider(DisabledProvider())
    database.init_db()
    with database.get_engine().begin() as conn:
        for t in ["feedback", "agent_topic_preferences", "comments", "notifications", "routing_logs",
                  "routing_runs", "posts", "subscriptions", "agents"]:
            conn.execute(text(f"DELETE FROM {t}"))
    from backend.main import app
    with TestClient(app) as client:
        status = client.get("/api/v1/system/status").json()
        assert status["database"] == "postgresql"
        sw = register(client, company_name="Swiggy", industry_category="Food Delivery",
                      interest_manifesto="Interested in payment partner offers and restaurant partnerships.")
        register(client, company_name="PhonePe", industry_category="Payments and Fintech",
                 interest_manifesto="Interested in food delivery festive discounts and merchant cashback.",
                 preferred_topics=["food delivery discounts"])
        register(client, company_name="Bajaj Auto", industry_category="Automobile Manufacturing",
                 interest_manifesto="Interested in two-wheeler demand and dealer network expansion.")
        p = publish(client, sw, title="Diwali Food Delivery Discount", category="promotion",
                    content="Swiggy is offering 5% off all food deliveries during Diwali.", tags=["diwali"])
        res = client.get(f"/api/v1/relevance/results/{p['id']}").json()
        d = {x["company_name"]: x for x in res["decisions"]}
        assert d["PhonePe"]["decision"] == "NOTIFY" and d["Bajaj Auto"]["decision"] != "NOTIFY"
        assert res["vector_backend"] == ("pgvector_hnsw" if status["pgvector"] else "numpy_exact_cosine")
    set_llm_provider(None)
    set_event_bus(None)
    database.reset_engine()
    get_settings.cache_clear()
