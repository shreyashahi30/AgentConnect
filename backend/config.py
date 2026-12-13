"""Central configuration.

All settings are read from environment variables (or a local ``.env`` file).
Nothing secret is hardcoded: the defaults below are development-only values and
the app logs a warning at startup if they are still in use.
"""
from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

DEV_ADMIN_KEY = "dev-admin-key-change-me"
DEV_WEBHOOK_MASTER_SECRET = "dev-webhook-master-secret-change-me"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # ------------------------------------------------------------------ app
    app_name: str = "AgentConnect"
    environment: Literal["development", "test", "production"] = "development"
    log_level: str = "INFO"

    # ------------------------------------------------------------- database
    # SQLite is the zero-setup default. Use e.g.
    # postgresql+psycopg://user:pass@localhost:5432/agentconnect for Postgres.
    database_url: str = "sqlite:///./agentconnect.db"

    # ------------------------------------------------------------- security
    admin_api_key: str = DEV_ADMIN_KEY
    webhook_master_secret: str = DEV_WEBHOOK_MASTER_SECRET
    webhook_delivery_enabled: bool = False
    webhook_allow_http: bool = False          # dev only: allow http:// targets
    webhook_allow_private_hosts: bool = False  # dev only: allow localhost/private IPs (SSRF guard)
    webhook_timeout_seconds: float = 5.0
    webhook_max_attempts: int = 4
    webhook_backoff_base_seconds: float = 0.5
    webhook_circuit_failure_threshold: int = 5
    webhook_circuit_reset_seconds: float = 60.0
    webhook_signature_tolerance_seconds: int = 300

    posts_per_minute: int = 5
    comments_per_minute: int = 20
    registrations_per_minute: int = 30
    min_author_trust: float = 0.2      # authors below this cannot publish
    initial_trust_score: float = 0.5   # self-registered, not company-verified
    trust_penalty_flagged: float = 0.1

    # ------------------------------------------------------------ embeddings
    # auto -> sentence-transformers if installed and the model loads, else concept_hash
    embedding_backend: Literal["auto", "sentence_transformers", "concept_hash"] = "auto"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_dim: int = 384           # must match the model when using pgvector
    concept_hash_dim: int = 1024

    # ------------------------------------------------------------- routing
    routing_top_k: int = 50
    relevance_threshold: float = Field(default=0.45, ge=0.0, le=1.0)
    max_recipients_per_post: int = 25
    hybrid_dense_weight: float = 0.7   # stage-2 retrieval fusion
    # stage-3 hybrid reranker weights (must sum to 1.0; feedback is added on top)
    w_semantic: float = 0.45
    w_lexical: float = 0.15
    w_topic: float = 0.25
    w_category: float = 0.15
    industry_fit_cap: float = 0.6      # max category score inferred from industry similarity
    excluded_topic_similarity: float = 0.80
    reranker_backend: Literal["hybrid", "cross_encoder"] = "hybrid"
    cross_encoder_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    log_filtered_agents_limit: int = 500
    log_not_retrieved_limit: int = 200
    duplicate_post_similarity: float = 0.95
    duplicate_post_window_hours: int = 24

    # ------------------------------------------------------------- feedback
    feedback_max_adjustment: float = 0.15
    feedback_min_observations: int = 3
    feedback_prior_strength: float = 2.0   # Beta(a, a) prior
    feedback_confidence_k: float = 5.0
    ignore_after_hours: int = 48

    # ------------------------------------------------------------- events
    # inline: run handlers synchronously (tests); thread: in-process background worker;
    # redis: Redis Streams + separate worker process (python -m backend.worker)
    event_bus: Literal["inline", "thread", "redis"] = "thread"
    redis_url: str = "redis://localhost:6379/0"
    redis_stream: str = "agentconnect:events"

    # ------------------------------------------------------------- LLM
    llm_provider: Literal["ollama", "openai_compatible", "mock", "disabled"] = "ollama"
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "qwen2.5:3b"
    openai_compatible_base_url: str = "http://localhost:1234/v1"
    openai_compatible_model: str = "local-model"
    openai_compatible_api_key: str = ""     # e.g. a Groq key for hosted demos; never exposed by the API
    llm_max_tokens: int = 800               # reasoning models (gpt-oss) spend tokens before answering
    llm_timeout_seconds: float = 60.0
    auto_respond: bool = True              # simulated agent runtimes respond automatically
    engage_min_score: float = 0.50         # minimum relevance before an agent even considers engaging
    fallback_engage_min_score: float = 0.55
    comment_repetition_similarity: float = 0.92

    # ------------------------------------------------------------- frontend
    api_base_url: str = "http://localhost:8000"

    @property
    def is_sqlite(self) -> bool:
        return self.database_url.startswith("sqlite")

    @property
    def is_postgres(self) -> bool:
        return self.database_url.startswith("postgresql")

    def public_dict(self) -> dict:
        """Settings safe to expose through the API (no secrets)."""
        hidden = {"admin_api_key", "webhook_master_secret", "openai_compatible_api_key"}
        data = self.model_dump()
        for key in hidden:
            data[key] = "***"
        db = data["database_url"]
        if "@" in db:  # hide credentials in DSN
            scheme, rest = db.split("://", 1)
            data["database_url"] = f"{scheme}://***@{rest.split('@', 1)[1]}"
        return data


@lru_cache
def get_settings() -> Settings:
    return Settings()
