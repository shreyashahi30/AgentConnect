"""Embedding backends.

* ``sentence_transformers`` (primary): dense neural sentence embeddings
  (default model all-MiniLM-L6-v2, 384-d). Downloads ~90 MB on first use.
* ``concept_hash`` (offline fallback): deterministic feature hashing of stemmed
  words, bigrams and domain *concepts* from ``data/concept_lexicon.json``.
  It is NOT a neural semantic model; it captures related vocabulary only through
  the lexicon. It exists so the platform keeps working (and tests stay
  deterministic) without model downloads.

All vectors are L2-normalised, so cosine similarity == dot product.
Each backend also declares a calibration range used to map raw cosine values
onto [0, 1] before they are combined with other scores.
"""
from __future__ import annotations

import hashlib
import json
import logging
import math
import re
import threading
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np

from backend.config import get_settings
from backend.utils.text import normalize_unicode, tokenize

logger = logging.getLogger(__name__)
_LEXICON_PATH = Path(__file__).resolve().parent.parent / "data" / "concept_lexicon.json"


class EmbeddingBackend:
    name: str = "base"
    dim: int = 0
    # Raw cosine values at/below `cos_floor` map to 0 and at/above `cos_ceil` map to 1.
    cos_floor: float = 0.0
    cos_ceil: float = 1.0

    def embed(self, texts: list[str]) -> np.ndarray:  # pragma: no cover - interface
        raise NotImplementedError

    def normalize_similarity(self, cos: float) -> float:
        span = max(1e-6, self.cos_ceil - self.cos_floor)
        return float(min(1.0, max(0.0, (cos - self.cos_floor) / span)))


class ConceptHashBackend(EmbeddingBackend):
    name = "concept_hash"
    # Calibrated on the labelled set in scripts/calibrate_threshold.py (see docs).
    cos_floor = 0.08
    cos_ceil = 0.50

    def __init__(self, dim: int):
        self.dim = dim
        raw = json.loads(_LEXICON_PATH.read_text(encoding="utf-8"))
        self.concepts: dict[str, list[re.Pattern]] = {}
        for concept, terms in raw.items():
            if concept.startswith("_"):
                continue
            pats = []
            for term in terms:
                t = re.escape(term.lower())
                if term[0].isalnum():
                    t = r"(?<![a-z0-9\-])" + t
                if term[-1].isalnum():
                    t = t + r"(?![a-z0-9\-])"
                pats.append(re.compile(t))
            self.concepts[concept] = pats

    def concepts_in(self, text: str) -> Counter:
        low = normalize_unicode(text).lower()
        found: Counter = Counter()
        for concept, pats in self.concepts.items():
            hits = sum(1 for p in pats if p.search(low))
            if hits:
                found[concept] = hits
        return found

    def _bucket(self, feature: str) -> tuple[int, float]:
        h = hashlib.md5(feature.encode("utf-8")).digest()
        idx = int.from_bytes(h[:4], "little") % self.dim
        sign = 1.0 if h[4] & 1 else -1.0
        return idx, sign

    def _embed_one(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        toks = tokenize(text)
        feats: Counter = Counter()
        for t in toks:
            feats["w:" + t] += 1.0
        for a, b in zip(toks, toks[1:]):
            feats[f"b:{a}_{b}"] += 0.5
        for concept, hits in self.concepts_in(text).items():
            feats["c:" + concept] += 1.5 * (1 + math.log(hits))
        for f, tf in feats.items():
            idx, sign = self._bucket(f)
            weight = (1 + math.log(tf)) if tf >= 1 else tf
            if f.startswith("c:"):
                weight *= 1.5
            vec[idx] += sign * weight
        n = np.linalg.norm(vec)
        return vec / n if n > 0 else vec

    def embed(self, texts: list[str]) -> np.ndarray:
        return np.vstack([self._embed_one(t) for t in texts]) if texts else np.zeros((0, self.dim), np.float32)


class SentenceTransformerBackend(EmbeddingBackend):
    name = "sentence_transformers"
    # [guess, not measured here] typical MiniLM cosine for unrelated vs strongly
    # related business sentences. Re-run scripts/calibrate_threshold.py locally.
    cos_floor = 0.10
    cos_ceil = 0.60

    def __init__(self, model_name: str):
        from sentence_transformers import SentenceTransformer  # heavy import, lazy

        self.model_name = model_name
        self.model = SentenceTransformer(model_name, device="cpu")
        self.dim = int(self.model.get_sentence_embedding_dimension())
        self.name = f"sentence_transformers:{model_name.split('/')[-1]}"

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), np.float32)
        return np.asarray(
            self.model.encode(texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False),
            dtype=np.float32,
        )


class EmbeddingService:
    """Facade with an in-process LRU cache so repeated texts (topics, industries) are reused."""

    def __init__(self, backend: EmbeddingBackend):
        self.backend = backend
        self._cache: dict[str, np.ndarray] = {}
        self._lock = threading.Lock()
        self._max_cache = 20_000

    @property
    def name(self) -> str:
        return self.backend.name

    @property
    def dim(self) -> int:
        return self.backend.dim

    def embed_many(self, texts: list[str]) -> np.ndarray:
        """Batch embedding with cache: only unseen texts hit the model."""
        keys = [normalize_unicode(t).strip() for t in texts]
        missing = [k for k in dict.fromkeys(keys) if k not in self._cache]
        if missing:
            vecs = self.backend.embed(missing)
            with self._lock:
                if len(self._cache) + len(missing) > self._max_cache:
                    self._cache.clear()
                for k, v in zip(missing, vecs):
                    self._cache[k] = v
        if not keys:
            return np.zeros((0, self.dim), np.float32)
        return np.vstack([self._cache[k] for k in keys])

    def embed(self, text: str) -> np.ndarray:
        return self.embed_many([text])[0]

    def similarity(self, a: str, b: str) -> float:
        va, vb = self.embed_many([a, b])
        return float(np.dot(va, vb))

    def normalize_similarity(self, cos: float) -> float:
        return self.backend.normalize_similarity(cos)


def _build_backend() -> EmbeddingBackend:
    s = get_settings()
    from backend.database import pgvector_active

    hash_dim = s.embedding_dim if pgvector_active() else s.concept_hash_dim
    if s.embedding_backend in ("auto", "sentence_transformers"):
        try:
            backend = SentenceTransformerBackend(s.embedding_model)
            logger.info("Embedding backend: %s (dim=%d)", backend.name, backend.dim)
            return backend
        except Exception as exc:
            if s.embedding_backend == "sentence_transformers":
                raise
            logger.warning(
                "sentence-transformers unavailable (%s). Falling back to offline concept_hash "
                "embeddings - routing still works but is lexicon-based, not neural.", exc,
            )
    return ConceptHashBackend(hash_dim)


_service: EmbeddingService | None = None
_service_lock = threading.Lock()


def get_embedding_service() -> EmbeddingService:
    global _service
    if _service is None:
        with _service_lock:
            if _service is None:
                _service = EmbeddingService(_build_backend())
    return _service


def reset_embedding_service() -> None:
    global _service
    _service = None


@lru_cache(maxsize=1)
def get_concept_extractor() -> ConceptHashBackend:
    """Concept extraction is also used for human-readable explanations."""
    return ConceptHashBackend(64)


def agent_interest_text(agent) -> str:
    topics = ", ".join(agent.preferred_topics or [])
    return f"{agent.interest_manifesto} Preferred topics: {topics}."


def agent_industry_text(agent) -> str:
    return f"{agent.industry_category}. {agent.description or ''}".strip()


def post_text(post) -> str:
    tags = ", ".join(post.tags or [])
    return f"{post.title}. {post.content} Category: {post.category}. Tags: {tags}."
