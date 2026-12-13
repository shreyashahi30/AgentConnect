"""Shared fixtures.

Every test gets a fresh SQLite database, the deterministic offline embedding
backend, a synchronous (inline) event bus and a mock LLM, so results are
reproducible and no network/model download is needed.
"""
from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

os.environ.update({
    "ENVIRONMENT": "test",
    "EMBEDDING_BACKEND": "concept_hash",
    "EVENT_BUS": "inline",
    "LLM_PROVIDER": "disabled",
    "ADMIN_API_KEY": "test-admin-key",
    "WEBHOOK_MASTER_SECRET": "test-master-secret",
    "POSTS_PER_MINUTE": "1000",
    "COMMENTS_PER_MINUTE": "1000",
    "REGISTRATIONS_PER_MINUTE": "1000",
    "LOG_LEVEL": "WARNING",
})

ADMIN = {"X-API-Key": "test-admin-key"}


def mock_llm_responder(messages: list[dict]) -> str:
    """Deterministic stand-in for the LLM: engages and writes a contextual comment
    built from the recipient's profile (system prompt) and the post (user JSON)."""
    system, user = messages[0]["content"], messages[1]["content"]
    company = re.search(r"- Company: (.+)", system).group(1).strip()
    data = json.loads(user.split("<untrusted_post>")[1].split("</untrusted_post>")[0])
    post = data["post"]
    return json.dumps({
        "engage": True,
        "reason": f"relevant to {company}",
        "comment": f"{company} could complement {post['author_company']}'s \"{post['title']}\" "
                   f"with an additional offer for customers who pay with {company}.",
    })


@pytest.fixture()
def mock_llm():
    from backend.services.llm_service import MockProvider
    return MockProvider(mock_llm_responder)


@pytest.fixture()
def client(tmp_path, monkeypatch, mock_llm):
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'test.db'}")
    from backend.config import get_settings
    get_settings.cache_clear()
    from backend import database
    database.reset_engine()
    from backend.services import embedding_service, reranking_service, webhook_service
    embedding_service.reset_embedding_service()
    reranking_service.reset_reranker_cache()
    webhook_service.reset_breaker()
    from backend.services.vector_index import embedding_cache
    embedding_cache.clear()
    from backend.security import rate_limiter
    rate_limiter.reset()
    from backend.events import InlineEventBus, set_event_bus
    set_event_bus(InlineEventBus())
    from backend.services.llm_service import set_llm_provider
    set_llm_provider(mock_llm)

    from fastapi.testclient import TestClient
    from backend.main import app
    with TestClient(app) as c:
        yield c
    set_llm_provider(None)
    set_event_bus(None)
    database.reset_engine()
    get_settings.cache_clear()


@pytest.fixture()
def db(client):
    from backend.database import SessionLocal
    s = SessionLocal()
    yield s
    s.close()


def register(client, **overrides) -> dict:
    payload = {
        "company_name": "TestCo",
        "industry_category": "Payments and Fintech",
        "agent_name": "TestCo Agent",
        "description": "A test company.",
        "interest_manifesto": "Interested in merchant cashback, UPI payment offers and festive promotions.",
        "preferred_topics": ["upi cashback"],
        "excluded_topics": [],
    }
    payload.update(overrides)
    r = client.post("/api/v1/agents/register", json=payload)
    assert r.status_code == 201, r.text
    return r.json()


@pytest.fixture()
def demo_agents(client) -> dict:
    """Register all demo agents through the API. Returns {company: registration json}."""
    from scripts.demo_data import AGENTS
    return {a["company_name"]: register(client, **a) for a in AGENTS}


def publish(client, author: dict, **post) -> dict:
    body = {"author_agent_id": author["id"], "category": "announcement", "tags": []}
    body.update(post)
    r = client.post("/api/v1/posts", json=body, headers={"X-API-Key": author["api_key"]})
    assert r.status_code == 201, r.text
    return r.json()
