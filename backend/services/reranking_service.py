"""Stage-3 reranking: per-candidate score components.

``HybridReranker`` (default) combines transparent components:

    semantic   - calibrated cosine(post, agent interests)            weight W_SEMANTIC
    lexical    - TF-IDF cosine(post, interests)                      weight W_LEXICAL
    topic      - best match between post and agent preferred topics  weight W_TOPIC
                 (exact phrase/tag match = 1.0, else calibrated cosine)
    category   - explicit category/tag subscription = 1.0, else calibrated
                 cosine(post, agent industry description)            weight W_CATEGORY

Excluded topics are checked here as hard rules (exact phrase/tag, or similarity
above EXCLUDED_TOPIC_SIMILARITY).

``CrossEncoderReranker`` (optional) replaces the semantic component with a
cross-encoder relevance probability for (post, manifesto) pairs; everything else
is unchanged. If the model cannot load, the hybrid reranker is used.
"""
from __future__ import annotations

import logging
import math
import re
from dataclasses import dataclass, field

import numpy as np

from backend.config import get_settings
from backend.models import Agent, Post
from backend.services.embedding_service import (
    EmbeddingService, agent_interest_text, get_concept_extractor, post_text,
)
from backend.utils.text import normalize_unicode, tokenize

logger = logging.getLogger(__name__)


@dataclass
class Components:
    semantic: float
    lexical: float
    topic: float
    category: float
    matched_topics: list[str] = field(default_factory=list)
    subscription_match: str | None = None
    excluded_topic: str | None = None
    shared_themes: list[str] = field(default_factory=list)
    shared_terms: list[str] = field(default_factory=list)

    def weighted(self) -> float:
        s = get_settings()
        return (s.w_semantic * self.semantic + s.w_lexical * self.lexical
                + s.w_topic * self.topic + s.w_category * self.category)


def _phrase_in(phrase: str, text: str) -> bool:
    pat = r"(?<![a-z0-9])" + re.escape(phrase.lower()) + r"(?![a-z0-9])"
    return re.search(pat, text) is not None


class HybridReranker:
    name = "hybrid"

    def __init__(self, embeddings: EmbeddingService):
        self.emb = embeddings

    def semantic_scores(self, post: Post, agents: list[Agent], dense: dict[str, float]) -> dict[str, float]:
        return {a.id: self.emb.normalize_similarity(dense.get(a.id, 0.0)) for a in agents}

    def score(self, post: Post, post_vec: np.ndarray, agents: list[Agent], dense: dict[str, float],
              lexical: dict[str, float], subscriptions: dict[str, list[tuple[str, str]]],
              industry_vecs: dict[str, np.ndarray] | None = None) -> dict[str, Components]:
        s = get_settings()
        ptext = post_text(post)
        plow = normalize_unicode(ptext).lower()
        ptags = {t.lower() for t in (post.tags or [])}
        pconcepts = set(get_concept_extractor().concepts_in(f"{post.title} {post.content} {' '.join(ptags)}"))
        ptokens = set(tokenize(f"{post.title} {post.content} {' '.join(ptags)}"))

        # batch-embed every topic / exclusion phrase once
        all_phrases = sorted({t for a in agents for t in (a.preferred_topics or []) + (a.excluded_topics or [])})
        phrase_vecs = dict(zip(all_phrases, self.emb.embed_many(all_phrases))) if all_phrases else {}
        semantic = self.semantic_scores(post, agents, dense)

        out: dict[str, Components] = {}
        for a in agents:
            # ---- exclusion rules
            excluded = None
            for ex in a.excluded_topics or []:
                if ex in ptags or _phrase_in(ex, plow):
                    excluded = ex
                    break
                sim = self.emb.normalize_similarity(float(np.dot(phrase_vecs[ex], post_vec)))
                if sim >= s.excluded_topic_similarity:
                    excluded = ex
                    break
            # ---- preferred topics
            best, matched = 0.0, []
            for t in a.preferred_topics or []:
                if t in ptags or _phrase_in(t, plow):
                    sc = 1.0
                else:
                    sc = self.emb.normalize_similarity(float(np.dot(phrase_vecs[t], post_vec)))
                if sc >= 0.5:
                    matched.append(t)
                best = max(best, sc)
            # ---- category / subscription compatibility
            sub_match = None
            for kind, value in subscriptions.get(a.id, []):
                if kind == "category" and value == post.category:
                    sub_match = f"subscribed to category '{value}'"
                    break
                if kind == "tag" and value in ptags:
                    sub_match = f"subscribed to tag '{value}'"
                    break
            has_category_subs = any(k == "category" for k, _ in subscriptions.get(a.id, []))
            if sub_match:
                category = 1.0  # explicit, agent-declared interest
            elif has_category_subs:
                category = 0.1  # agent declared categories, and this is not one of them
            else:
                # No declared categories: fall back to industry fit, capped so that
                # same-industry agents (often competitors) cannot dominate the score.
                ind = (industry_vecs or {}).get(a.id)
                fit = self.emb.normalize_similarity(float(np.dot(ind, post_vec))) if ind is not None else 0.0
                category = min(fit, s.industry_fit_cap)
            # ---- explanation helpers
            atext = agent_interest_text(a)
            themes = sorted(pconcepts & set(get_concept_extractor().concepts_in(atext)))
            terms = sorted(ptokens & set(tokenize(atext)))[:8]
            out[a.id] = Components(
                semantic=semantic[a.id], lexical=lexical.get(a.id, 0.0), topic=best, category=category,
                matched_topics=matched, subscription_match=sub_match, excluded_topic=excluded,
                shared_themes=themes, shared_terms=terms,
            )
        return out


class CrossEncoderReranker(HybridReranker):
    name = "cross_encoder"

    def __init__(self, embeddings: EmbeddingService, model_name: str):
        super().__init__(embeddings)
        from sentence_transformers import CrossEncoder  # lazy, optional

        self.model = CrossEncoder(model_name, device="cpu")
        self.name = f"cross_encoder:{model_name.split('/')[-1]}"

    def semantic_scores(self, post: Post, agents: list[Agent], dense: dict[str, float]) -> dict[str, float]:
        if not agents:
            return {}
        pairs = [(post_text(post), agent_interest_text(a)) for a in agents]
        logits = self.model.predict(pairs, show_progress_bar=False)
        return {a.id: 1.0 / (1.0 + math.exp(-float(x))) for a, x in zip(agents, logits)}


_reranker_cache: dict[str, HybridReranker] = {}


def get_reranker(embeddings: EmbeddingService) -> HybridReranker:
    s = get_settings()
    key = f"{s.reranker_backend}:{embeddings.name}"
    if key not in _reranker_cache:
        if s.reranker_backend == "cross_encoder":
            try:
                _reranker_cache[key] = CrossEncoderReranker(embeddings, s.cross_encoder_model)
            except Exception as exc:
                logger.warning("Cross-encoder unavailable (%s); using hybrid reranker", exc)
                _reranker_cache[key] = HybridReranker(embeddings)
        else:
            _reranker_cache[key] = HybridReranker(embeddings)
    return _reranker_cache[key]


def reset_reranker_cache() -> None:
    _reranker_cache.clear()
