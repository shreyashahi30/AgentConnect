"""Three-stage relevance routing engine.

    Stage 1  SQL metadata filter   active, not the author, has embedding, not muting the
                                   post category, not blocking the author / its industry
    Stage 2  hybrid retrieval      dense cosine top-K  UNION  TF-IDF lexical top-K,
                                   fused score = a*dense_norm + (1-a)*lexical, keep top-K
    Stage 3  rerank + decide       weighted components + bounded feedback adjustment,
                                   excluded-topic hard rule, threshold, per-post cap

Every agent gets a logged decision (FILTERED / NOT_RETRIEVED / EXCLUDED_TOPIC /
BELOW_THRESHOLD / CAPPED / NOTIFY) with scores and a human-readable reason.
No outcome is hardcoded: all scores are computed from the stored profiles.
"""
from __future__ import annotations

import logging
import time
import math
from collections import Counter
from dataclasses import dataclass

import numpy as np
from sqlalchemy import and_, exists, func, not_, true
from sqlalchemy.orm import Session, defer

from backend.config import get_settings
from backend.models import Agent, Post, RoutingLog, RoutingRun, Subscription
from backend.services import feedback_service
from backend.services.embedding_service import (
    agent_interest_text, get_embedding_service, post_text,
)
from backend.services.reranking_service import Components, get_reranker
from backend.services.vector_index import embedding_cache, get_vector_index
from backend.utils.text import clip01, tokenize

logger = logging.getLogger(__name__)


@dataclass
class RoutingOutcome:
    run: RoutingRun
    logs: list[RoutingLog]
    selected: list[RoutingLog]


# --------------------------------------------------------------- stage 1
def _eligible_query(db: Session, post: Post, author: Agent):
    sub = Subscription
    # embeddings are deferred: they come from the reusable embedding cache / pgvector
    return (db.query(Agent)
            .options(defer(Agent.interest_embedding), defer(Agent.industry_embedding))
            .filter(
                Agent.is_active.is_(True),
                Agent.id != post.author_agent_id,
                Agent.interest_embedding.isnot(None),
                not_(exists().where(and_(sub.agent_id == Agent.id, sub.kind == "mute_category",
                                         sub.value == post.category))),
                not_(exists().where(and_(sub.agent_id == Agent.id, sub.kind == "block_industry",
                                         sub.value == func.lower(author.industry_category)))),
                not_(exists().where(and_(sub.agent_id == Agent.id, sub.kind == "block_agent",
                                         sub.value == author.id))),
            ))


def _filter_reason(agent: Agent, post: Post, author: Agent, subs: list[tuple[str, str]]) -> str:
    if agent.id == post.author_agent_id:
        return "Publishing agent is never notified about its own post."
    if not agent.is_active:
        return "Agent is deactivated."
    if agent.embedding_model is None:
        return "Agent has no interest embedding yet."
    for kind, value in subs:
        if kind == "mute_category" and value == post.category:
            return f"Agent muted the post category '{post.category}'."
        if kind == "block_industry" and value == author.industry_category.lower():
            return f"Agent blocks posts from the '{author.industry_category}' industry."
        if kind == "block_agent" and value == author.id:
            return f"Agent blocks posts from {author.company_name}."
    return "Excluded by metadata rules."


# --------------------------------------------------------------- stage 2
def _lexical_scores(post: Post, agents: list[Agent]) -> dict[str, float]:
    """Compute TF-IDF cosine similarity without compiled ML dependencies.

    This mirrors the previous TfidfVectorizer configuration: custom tokenize,
    lowercase=False, unigram + bigram features, sublinear term frequency,
    smoothed IDF and L2 normalization. Keeping this implementation in pure
    Python avoids Windows Application Control blocks on scikit-learn DLLs.
    """
    if not agents:
        return {}

    texts = [agent_interest_text(a) for a in agents] + [post_text(post)]
    documents: list[Counter[str]] = []
    document_frequency: Counter[str] = Counter()

    for text in texts:
        tokens = tokenize(text)
        features = tokens + [f"{tokens[i]} {tokens[i + 1]}" for i in range(len(tokens) - 1)]
        counts = Counter(features)
        documents.append(counts)
        document_frequency.update(counts.keys())

    n_docs = len(documents)
    if not document_frequency:
        return {a.id: 0.0 for a in agents}

    idf = {
        term: math.log((1.0 + n_docs) / (1.0 + df)) + 1.0
        for term, df in document_frequency.items()
    }

    vectors: list[dict[str, float]] = []
    for counts in documents:
        weighted = {
            term: (1.0 + math.log(count)) * idf[term]
            for term, count in counts.items()
        }
        norm = math.sqrt(sum(value * value for value in weighted.values()))
        if norm:
            weighted = {term: value / norm for term, value in weighted.items()}
        vectors.append(weighted)

    post_vector = vectors[-1]
    if not post_vector:
        return {a.id: 0.0 for a in agents}

    scores = {}
    for agent, vector in zip(agents, vectors[:-1]):
        # Dot product of L2-normalized sparse TF-IDF vectors.
        if len(vector) > len(post_vector):
            vector, target = post_vector, vector
        else:
            target = post_vector
        scores[agent.id] = float(sum(value * target.get(term, 0.0)
                                     for term, value in vector.items()))
    return scores


# --------------------------------------------------------------- explanations
def _explain(decision: str, c: Components | None, final: float | None, threshold: float,
             adj_detail: dict | None, agent: Agent) -> str:
    if c is None:
        return ""
    parts = []
    if c.excluded_topic:
        return (f"Rejected: post matches excluded topic '{c.excluded_topic}' "
                f"declared by {agent.company_name}.")
    strengths = []
    if c.semantic >= 0.5:
        strengths.append(f"strong semantic match with interests ({c.semantic:.2f})")
    elif c.semantic >= 0.25:
        strengths.append(f"moderate semantic match ({c.semantic:.2f})")
    if c.matched_topics:
        strengths.append("matches preferred topics: " + ", ".join(f"'{t}'" for t in c.matched_topics[:4]))
    if c.subscription_match:
        strengths.append(c.subscription_match)
    elif c.category >= 0.5:
        strengths.append(f"industry fits the post ({c.category:.2f})")
    if c.shared_themes:
        strengths.append("shared themes: " + ", ".join(t.replace("_", " ") for t in c.shared_themes))
    if c.shared_terms:
        strengths.append("shared terms: " + ", ".join(c.shared_terms[:5]))
    weak = []
    if c.semantic < 0.25:
        weak.append(f"weak semantic match ({c.semantic:.2f})")
    if c.topic < 0.3:
        weak.append("no preferred-topic overlap")
    if c.category < 0.3:
        weak.append("industry unrelated to the post")
    if not c.shared_themes:
        weak.append("no shared business themes")
    fb = ""
    if adj_detail and adj_detail.get("adjustment"):
        fb = f" Feedback adjustment {adj_detail['adjustment']:+.3f} from past engagement on similar topics."
    if decision == "NOTIFY":
        parts.append(f"Selected (score {final:.2f} >= {threshold:.2f}): " + "; ".join(strengths or ["combined score above threshold"]) + ".")
    elif decision == "CAPPED":
        parts.append(f"Above threshold ({final:.2f}) but outside the per-post recipient cap.")
    elif decision == "BELOW_THRESHOLD":
        why = "; ".join(weak) if weak else "combined evidence too weak"
        parts.append(f"Rejected (score {final:.2f} < {threshold:.2f}): {why}.")
        if strengths:
            parts.append(" Partial signals: " + "; ".join(strengths) + ".")
    return "".join(parts) + fb


# --------------------------------------------------------------- main entry
def route_post(db: Session, post: Post, *, dry_run: bool = False, threshold: float | None = None,
               top_k: int | None = None) -> RoutingOutcome:
    s = get_settings()
    threshold = s.relevance_threshold if threshold is None else threshold
    top_k = s.routing_top_k if top_k is None else top_k
    emb = get_embedding_service()
    reranker = get_reranker(emb)
    index = get_vector_index(db)
    timings: dict[str, float] = {}
    author = db.get(Agent, post.author_agent_id)

    # post vector (re-embed if it was produced by another backend)
    if post.post_embedding is None or post.embedding_model != emb.name:
        post.post_embedding = emb.embed(post_text(post)).tolist()
        post.embedding_model = emb.name
    post_vec = np.asarray(post.post_embedding, dtype=np.float32)

    # ---- Stage 1
    t0 = time.perf_counter()
    eligible = _eligible_query(db, post, author).all()
    total_agents = db.query(func.count(Agent.id)).scalar() or 0
    timings["stage1_sql_filter"] = round((time.perf_counter() - t0) * 1000, 2)

    run = RoutingRun(post_id=post.id, dry_run=dry_run, threshold=threshold, top_k=top_k,
                     embedding_backend=emb.name, reranker_backend=reranker.name, vector_backend=index.name,
                     total_agents=total_agents, eligible_count=len(eligible))
    db.add(run)
    db.flush()
    logs: list[RoutingLog] = []

    eligible_ids = {a.id for a in eligible}
    filtered = (db.query(Agent).options(defer(Agent.interest_embedding), defer(Agent.industry_embedding)).filter(Agent.id.notin_(eligible_ids) if eligible_ids else true())
                .limit(s.log_filtered_agents_limit).all())
    if filtered:
        fsubs: dict[str, list] = {}
        for sub in db.query(Subscription).filter(Subscription.agent_id.in_([a.id for a in filtered])).all():
            fsubs.setdefault(sub.agent_id, []).append((sub.kind, sub.value))
        for a in filtered:
            logs.append(RoutingLog(run_id=run.id, post_id=post.id, target_agent_id=a.id, stage_reached=1,
                                   decision="FILTERED", reason=_filter_reason(a, post, author, fsubs.get(a.id, []))))

    # ---- Stage 2
    t0 = time.perf_counter()
    dense = index.search(db, post_vec, eligible, top_k)
    lexical = _lexical_scores(post, eligible)
    lex_top = sorted(lexical, key=lexical.get, reverse=True)[:top_k]
    pool = set(dense) | {i for i in lex_top if lexical[i] > 0}
    # dense score for lexical-only candidates (cheap: we have their stored vectors)
    by_id = {a.id: a for a in eligible}
    missing = pool - set(dense)
    if missing:
        vecs = embedding_cache.interest(db, [by_id[i] for i in missing])
        for aid in missing:
            dense[aid] = float(np.dot(vecs[aid], post_vec)) if aid in vecs else 0.0
    fused = {aid: s.hybrid_dense_weight * emb.normalize_similarity(dense[aid])
             + (1 - s.hybrid_dense_weight) * lexical.get(aid, 0.0) for aid in pool}
    candidates_ids = sorted(fused, key=fused.get, reverse=True)[:top_k]
    candidates = [by_id[i] for i in candidates_ids]
    timings["stage2_hybrid_retrieval"] = round((time.perf_counter() - t0) * 1000, 2)

    candidate_set = set(candidates_ids)
    not_retrieved = [a for a in eligible if a.id not in candidate_set]
    # log the closest misses (most useful for "why wasn't X notified?"); counts are on the run
    not_retrieved.sort(key=lambda a: fused.get(a.id, -1.0), reverse=True)
    for a in not_retrieved[: s.log_not_retrieved_limit]:
        logs.append(RoutingLog(
            run_id=run.id, post_id=post.id, target_agent_id=a.id, stage_reached=2,
            vector_score=dense.get(a.id), lexical_score=lexical.get(a.id), retrieval_score=fused.get(a.id),
            decision="NOT_RETRIEVED",
            reason=f"Not in the top-{top_k} candidates by dense or lexical similarity."))

    # ---- Stage 3
    t0 = time.perf_counter()
    subs: dict[str, list] = {}
    if candidates:
        for sub in (db.query(Subscription)
                    .filter(Subscription.agent_id.in_(candidates_ids), Subscription.kind.in_(["category", "tag"]))
                    .all()):
            subs.setdefault(sub.agent_id, []).append((sub.kind, sub.value))
    comps = reranker.score(post, post_vec, candidates, dense, lexical, subs,
                           embedding_cache.industry(db, candidates))
    adjustments = feedback_service.get_adjustments(db, candidates_ids, feedback_service.post_topics(post))
    timings["stage3_rerank"] = round((time.perf_counter() - t0) * 1000, 2)

    scored = []
    for a in candidates:
        c = comps[a.id]
        rerank = c.weighted()
        adj_d = adjustments.get(a.id, {"adjustment": 0.0, "topics": []})
        final = clip01(rerank + adj_d["adjustment"])
        scored.append((a, c, rerank, adj_d, final))
    scored.sort(key=lambda x: x[4], reverse=True)

    selected: list[RoutingLog] = []
    for a, c, rerank, adj_d, final in scored:
        if c.excluded_topic:
            decision = "EXCLUDED_TOPIC"
        elif final >= threshold:
            decision = "NOTIFY" if len(selected) < s.max_recipients_per_post else "CAPPED"
        else:
            decision = "BELOW_THRESHOLD"
        log = RoutingLog(
            run_id=run.id, post_id=post.id, target_agent_id=a.id, stage_reached=3,
            vector_score=round(dense.get(a.id, 0.0), 4), lexical_score=round(c.lexical, 4),
            retrieval_score=round(fused[a.id], 4), rerank_score=round(rerank, 4),
            feedback_adjustment=adj_d["adjustment"], final_score=round(final, 4), decision=decision,
            reason=_explain(decision, c, final, threshold, adj_d, a),
            components={
                "semantic": round(c.semantic, 4), "lexical": round(c.lexical, 4),
                "topic": round(c.topic, 4), "category": round(c.category, 4),
                "weights": {"semantic": s.w_semantic, "lexical": s.w_lexical,
                            "topic": s.w_topic, "category": s.w_category},
                "matched_topics": c.matched_topics, "subscription_match": c.subscription_match,
                "excluded_topic": c.excluded_topic, "shared_themes": c.shared_themes,
                "shared_terms": c.shared_terms, "feedback": adj_d,
            },
            status="NOTIFIED" if (decision == "NOTIFY" and not dry_run) else "NONE",
        )
        logs.append(log)
        if decision == "NOTIFY":
            selected.append(log)

    run.candidate_count = len(candidates)
    run.selected_count = len(selected)
    run.stage_timings_ms = timings
    db.add_all(logs)
    if not dry_run:
        post.routing_status = "routed"
    db.commit()
    return RoutingOutcome(run=run, logs=logs, selected=selected)


def latest_run(db: Session, post_id: str, include_dry_run: bool = True) -> RoutingRun | None:
    q = db.query(RoutingRun).filter(RoutingRun.post_id == post_id)
    if not include_dry_run:
        q = q.filter(RoutingRun.dry_run.is_(False))
    return q.order_by(RoutingRun.created_at.desc()).first()


def run_to_dict(db: Session, run: RoutingRun) -> dict:
    logs = db.query(RoutingLog).filter(RoutingLog.run_id == run.id).all()
    agents = {a.id: a for a in db.query(Agent).filter(Agent.id.in_([l.target_agent_id for l in logs])).all()} if logs else {}
    emb = get_embedding_service()
    order = {"NOTIFY": 0, "CAPPED": 1, "BELOW_THRESHOLD": 2, "EXCLUDED_TOPIC": 3, "NOT_RETRIEVED": 4, "FILTERED": 5}
    decisions = []
    for l in sorted(logs, key=lambda x: (order.get(x.decision, 9), -(x.final_score or -1))):
        a = agents.get(l.target_agent_id)
        sem = (l.components or {}).get("semantic")
        if sem is None and l.vector_score is not None:
            sem = round(emb.normalize_similarity(l.vector_score), 4)
        decisions.append({
            "agent_id": l.target_agent_id, "agent_name": a.agent_name if a else "?",
            "company_name": a.company_name if a else "?", "industry_category": a.industry_category if a else "?",
            "stage_reached": l.stage_reached, "semantic_similarity": l.vector_score, "semantic_score": sem,
            "lexical_score": l.lexical_score, "retrieval_score": l.retrieval_score, "rerank_score": l.rerank_score,
            "feedback_adjustment": l.feedback_adjustment or 0.0, "final_score": l.final_score,
            "decision": l.decision, "notified": l.decision == "NOTIFY" and not run.dry_run,
            "reason": l.reason, "components": l.components or {},
        })
    return {
        "run_id": run.id, "post_id": run.post_id, "dry_run": run.dry_run, "threshold": run.threshold,
        "top_k": run.top_k, "embedding_backend": run.embedding_backend, "reranker_backend": run.reranker_backend,
        "vector_backend": run.vector_backend, "total_agents": run.total_agents,
        "eligible_count": run.eligible_count, "candidate_count": run.candidate_count,
        "selected_count": run.selected_count, "stage_timings_ms": run.stage_timings_ms or {},
        "created_at": run.created_at, "decisions": decisions,
    }
