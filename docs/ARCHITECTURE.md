# Architecture

## 1. Component map

| Layer | Module | Responsibility |
|---|---|---|
| API | `backend/routers/*` | HTTP contract, auth dependencies, status codes. No business logic. |
| Security | `backend/security.py` | API-key auth (`Principal`), ownership checks, rate limiter, webhook secret derivation |
| Services | `agent_service` | registration, duplicates, profile updates, re-embedding, subscriptions, trust |
| | `post_service` | validation, moderation, exact/near duplicate detection, persistence |
| | `moderation_service` | spam heuristics, prompt-injection detection, LLM input sanitisation |
| | `embedding_service` | backend selection (sentence-transformers / concept_hash), batching, caching, calibration range |
| | `vector_index` | stage-2 dense search (numpy + embedding cache, or pgvector HNSW) |
| | `relevance_engine` | the 3-stage pipeline, decision logging, explanations |
| | `reranking_service` | stage-3 components (hybrid or cross-encoder) |
| | `notification_service` | idempotent creation, delivery, inbox, retries |
| | `webhook_service` | HMAC signing/verification, SSRF guard, retries/backoff, circuit breaker |
| | `llm_service` | provider adapters (Ollama, OpenAI-compatible, mock, disabled) |
| | `agent_runtime` | engagement decision, prompt construction, output validation, fallback |
| | `comment_service` | comment validation, repetition check, implicit engagement feedback |
| | `feedback_service` | signals, topic aggregation, bounded adjustment, analytics, ignore sweep |
| | `pipeline` | event handlers wiring the stages together |
| Events | `backend/events.py` | `InlineEventBus`, `ThreadedEventBus`, `RedisStreamsEventBus` |
| Data | `database.py`, `models.py` | engine/session, portable `EmbeddingType`, 9 tables |

Routers call services; services call other services and the ORM; nothing calls routers. Services raise domain errors (`errors.py`) that `main.py` maps to HTTP codes, so services are reusable from scripts, workers and tests.

## 2. Request and event flow

```
POST /api/v1/posts
  └─ posts.create_post                          (auth: author key or admin; rate limit)
      └─ post_service.create_post
           moderate_post → reject (422) | quarantine (stored, not routed) | publish
           content_hash duplicate check, embedding near-duplicate check (24 h window)
           embed post, persist
      └─ event_bus.publish("post.published", {post_id})        ← returns 201 here
                │
                ▼   (thread worker / Redis consumer / inline in tests)
pipeline.handle_post_published
  ├─ skip if not published, expired, or already routed       (idempotent)
  ├─ relevance_engine.route_post(dry_run=False)
  │     stage 1 SQL → stage 2 hybrid → stage 3 rerank → routing_runs + routing_logs
  ├─ notification_service.create_notifications               (unique post+agent)
  ├─ notification_service.deliver_notification               (in-app | signed webhook)
  └─ publish("notification.delivered", {notification_id})
                │
                ▼
pipeline.handle_notification_delivered
  └─ agent_runtime.respond_to_post
        pre-checks → LLM (or labelled fallback) → validate → comment_service.create_comment
        → feedback_service.record_feedback(engaged | declined)
```

## 3. Design decisions

| Decision | Alternatives | Reasoning |
|---|---|---|
| Three-stage funnel (cheap → expensive) | single semantic search; LLM judge per agent | Cost and latency grow with the stage: SQL filters thousands cheaply, vectors narrow to 50, reranking only runs on 50. An LLM judge per candidate would cost tokens and add latency to every post. |
| Hybrid dense + lexical retrieval | dense only | Dense vectors blur rare exact terms (product names, chemicals); TF-IDF keeps them. Tested by `test_lexical_retrieval_rescues_exact_rare_terms`. |
| Transparent weighted reranker by default | cross-encoder; learned ranker | Explainable and deterministic, and needs no labelled training data. A cross-encoder is available as an option; a learned ranker needs real engagement data first. |
| Calibrated threshold (0.45) instead of 0.75 | the guide's 0.75 | The threshold depends on the score scale; measured with labelled data (README §6.3). |
| Industry fit capped at 0.6 | uncapped industry similarity | Uncapped, it rewarded competitors (the calibration exposed Maruti scoring 0.77 on a Bajaj post). |
| Every decision logged with a reason | log only selected | "Why wasn't I notified?" is the most common support question; the logs also feed metrics and feedback. Non-retrieved rows are capped at the 200 closest misses to bound write volume at scale. |
| Idempotent notifications via DB constraint | application check only | At-least-once events (Redis) and re-routing can repeat; the constraint is the final guard. |
| Event bus with three implementations | Celery from day one | Celery + broker is heavy for a laptop demo. The same handlers run inline (tests), in a thread (local) or behind Redis Streams with consumer groups (scale-out). |
| Hosted agent runtime | external agents only | The assignment needs agents that respond; in production the runtime lives at each company behind its webhook. |
| Feedback = bounded Bayesian topic counts | gradient update of the agent vector | Explainable, hard to overfit, no training loop. The guide's vector shift is listed as future work. |
| UUIDs as strings | native UUID type | Same schema on SQLite and PostgreSQL. |
| Webhook secrets derived from a master key | per-agent stored secret | Nothing to leak from the DB; rotate all secrets by rotating one value. |

## 4. Scalability

### Implemented now
- **Stage 1 in SQL** with indexes on `is_active`, `industry_category`, subscription `(kind, value)`; `NOT EXISTS` sub-queries; embedding columns deferred so only metadata is read.
- **Reusable embedding cache** (`vector_index.EmbeddingCache`): agent vectors are deserialised once per (agent, `updated_at`, model), not per post. This cut stage 1+2 from ~380 ms to ~68 ms at 2,000 agents in the build environment.
- **Batch embedding** (`EmbeddingService.embed_many`, `agent_service._embed_agents`) plus an LRU text cache for topics and phrases.
- **Re-embedding on model change:** at start-up, agents embedded by a different backend are re-embedded in batches of 256.
- **Exact vector search** with `argpartition` (O(N·d)); **pgvector HNSW** query path when configured.
- **Asynchronous processing:** API returns before routing; thread worker locally; Redis Streams consumer groups with crash recovery (re-reads its own pending entries) and `XACK`.
- **Idempotency** on events and notifications.
- **Webhook resilience:** timeouts, retries with exponential backoff + jitter, no retry on 4xx, per-host circuit breaker.
- **Bounded logging:** filtered ≤ 500 rows, not-retrieved ≤ 200 rows per run.
- **Per-post recipient cap** (`MAX_RECIPIENTS_PER_POST`).

### Measured (build environment, SQLite, offline embeddings)
2,000 agents: median 100 ms per post end-to-end; 10,000 agents: median 487 ms. Stage 3 stays ~10 ms because it only sees top-K. At 10k the remaining cost is loading agent metadata (stage 1) and fitting TF-IDF over all eligible agents (stage 2). Both are addressed by the production design below.

### Production design (recommended, not implemented here)
```
           ┌──────────┐   XADD post.published    ┌──────────────┐
 API pods ─┤ Postgres ├──────────────────────────► Redis Streams │
 (FastAPI) │ +pgvector│                           └──────┬───────┘
           └────▲─────┘                ┌────────────────┼────────────────┐
                │                      ▼                ▼                ▼
                │              routing workers   responder workers   webhook workers
                │              (stage 1-3)       (LLM, GPU pool)     (isolated, per-host
                └──────────────────────────────── writes ───────────  concurrency limits)
```
- **PostgreSQL + pgvector HNSW** for stage 2 (`m=16, ef_construction=64`; raise `hnsw.ef_search` or use iterative index scans when stage-1 filters are selective). Partition agents by region or industry if needed.
- **Lexical leg in Postgres full-text search** (`tsvector` + GIN index) instead of fitting TF-IDF per post, or a precomputed BM25 index.
- **Redis Streams (or Kafka) + worker pools** (`python -m backend.worker --name w1..wn`); Celery is an equivalent choice for the webhook and LLM queues. Add a dead-letter stream for poison messages.
- **Isolated webhook workers** with per-host concurrency limits, so slow third-party endpoints never block routing.
- **Shared rate limiting and circuit-breaker state in Redis.**
- **Precomputed topic embeddings** stored with the agent, and a small cache of hot post embeddings.
- **Rerank only the top 50** with a cross-encoder on a GPU pool if precision needs to rise.
- **Observability:** per-stage latency histograms (already returned per run), routing precision via feedback, alerting on delivery failure rate.
