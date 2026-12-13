"""Exercise the sentence-transformers / cross-encoder adapter code with a fake model module
(the real models need a download; see test_optional_backends.py for the real-model test)."""
import sys
import types

import numpy as np
import pytest


@pytest.fixture()
def fake_st(monkeypatch):
    mod = types.ModuleType("sentence_transformers")

    class FakeST:
        def __init__(self, name, device="cpu"):
            self.name = name

        def get_sentence_embedding_dimension(self):
            return 8

        def encode(self, texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False):
            out = []
            for t in texts:
                v = np.array([len(t), t.count("a"), t.count("e"), 1, 0, 0, 0, 1], dtype=np.float32)
                out.append(v / np.linalg.norm(v))
            return np.vstack(out)

    class FakeCE:
        def __init__(self, name, device="cpu"):
            pass

        def predict(self, pairs, show_progress_bar=False):
            return [2.0 if "cashback" in b else -2.0 for _, b in pairs]

    mod.SentenceTransformer = FakeST
    mod.CrossEncoder = FakeCE
    monkeypatch.setitem(sys.modules, "sentence_transformers", mod)
    return mod


def test_sentence_transformer_backend_adapter(fake_st):
    from backend.services.embedding_service import EmbeddingService, SentenceTransformerBackend
    b = SentenceTransformerBackend("org/fake-model")
    assert b.dim == 8 and b.name == "sentence_transformers:fake-model"
    svc = EmbeddingService(b)
    m = svc.embed_many(["alpha", "beta", "alpha"])
    assert m.shape == (3, 8)
    assert np.allclose(np.linalg.norm(m, axis=1), 1.0)
    assert np.allclose(m[0], m[2])
    assert 0.0 <= svc.normalize_similarity(0.35) <= 1.0


def test_auto_backend_prefers_sentence_transformers(fake_st, monkeypatch):
    from backend.config import get_settings
    from backend.services import embedding_service
    monkeypatch.setattr(get_settings(), "embedding_backend", "auto")
    embedding_service.reset_embedding_service()
    assert embedding_service.get_embedding_service().name.startswith("sentence_transformers")
    embedding_service.reset_embedding_service()


def test_auto_backend_falls_back_when_model_fails(monkeypatch):
    mod = types.ModuleType("sentence_transformers")

    def boom(*a, **k):
        raise OSError("no network")
    mod.SentenceTransformer = boom
    monkeypatch.setitem(sys.modules, "sentence_transformers", mod)
    from backend.config import get_settings
    from backend.services import embedding_service
    monkeypatch.setattr(get_settings(), "embedding_backend", "auto")
    embedding_service.reset_embedding_service()
    assert embedding_service.get_embedding_service().name == "concept_hash"
    embedding_service.reset_embedding_service()


def test_cross_encoder_adapter(fake_st, client, demo_agents, monkeypatch):
    from backend.config import get_settings
    from backend.services import reranking_service
    monkeypatch.setattr(get_settings(), "reranker_backend", "cross_encoder")
    reranking_service.reset_reranker_cache()
    from tests.conftest import ADMIN, publish
    from tests.test_relevance import DIWALI
    p = publish(client, demo_agents["Swiggy"], **DIWALI)
    res = client.post(f"/api/v1/relevance/evaluate/{p['id']}", headers=ADMIN, json={"dry_run": True}).json()
    assert res["reranker_backend"].startswith("cross_encoder")
    d = {x["company_name"]: x for x in res["decisions"]}
    # fake CE scores sigmoid(+2) for manifestos mentioning cashback
    assert abs(d["PhonePe"]["components"]["semantic"] - 0.8808) < 1e-3
    reranking_service.reset_reranker_cache()
