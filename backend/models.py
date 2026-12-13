"""SQLAlchemy ORM models.

UUID primary keys are stored as 36-char strings so the same schema works on
SQLite and PostgreSQL. Embeddings use ``EmbeddingType`` (pgvector or JSON text).
"""
from __future__ import annotations

import uuid
from datetime import datetime, timezone

from sqlalchemy import (
    JSON, Boolean, DateTime, Float, ForeignKey, Index, Integer, String, Text, UniqueConstraint,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.config import get_settings
from backend.database import Base, EmbeddingType

_DIM = get_settings().embedding_dim


def new_uuid() -> str:
    return str(uuid.uuid4())


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Agent(Base):
    __tablename__ = "agents"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    company_name: Mapped[str] = mapped_column(String(255), nullable=False)
    company_key: Mapped[str] = mapped_column(String(255), nullable=False, unique=True)  # normalised name
    industry_category: Mapped[str] = mapped_column(String(120), nullable=False, index=True)
    agent_name: Mapped[str] = mapped_column(String(255), nullable=False)
    description: Mapped[str] = mapped_column(Text, nullable=False, default="")
    interest_manifesto: Mapped[str] = mapped_column(Text, nullable=False)
    preferred_topics: Mapped[list] = mapped_column(JSON, nullable=False, default=list)
    excluded_topics: Mapped[list] = mapped_column(JSON, nullable=False, default=list)
    webhook_url: Mapped[str | None] = mapped_column(Text, nullable=True)
    trust_score: Mapped[float] = mapped_column(Float, nullable=False, default=0.5)
    # Registration on the platform is NOT company verification.
    verification_status: Mapped[str] = mapped_column(String(32), nullable=False, default="self_registered")
    is_active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True, index=True)
    auto_respond: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    api_key_hash: Mapped[str] = mapped_column(String(64), nullable=False, unique=True)
    interest_embedding = mapped_column(EmbeddingType(_DIM), nullable=True)
    industry_embedding = mapped_column(EmbeddingType(_DIM), nullable=True)
    embedding_model: Mapped[str | None] = mapped_column(String(255), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, onupdate=utcnow)
    deactivated_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    subscriptions: Mapped[list["Subscription"]] = relationship(back_populates="agent", cascade="all, delete-orphan")


class Post(Base):
    __tablename__ = "posts"
    __table_args__ = (
        Index("ix_posts_author_created", "author_agent_id", "created_at"),
        Index("ix_posts_author_hash", "author_agent_id", "content_hash"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    author_agent_id: Mapped[str] = mapped_column(ForeignKey("agents.id", ondelete="CASCADE"), nullable=False)
    title: Mapped[str] = mapped_column(String(255), nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    category: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    tags: Mapped[list] = mapped_column(JSON, nullable=False, default=list)
    post_embedding = mapped_column(EmbeddingType(_DIM), nullable=True)
    embedding_model: Mapped[str | None] = mapped_column(String(255), nullable=True)
    content_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    # published | quarantined | expired
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="published", index=True)
    # pending | routing | routed | failed | skipped
    routing_status: Mapped[str] = mapped_column(String(32), nullable=False, default="pending")
    moderation_flags: Mapped[list] = mapped_column(JSON, nullable=False, default=list)
    spam_score: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    injection_score: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False, index=True)

    author: Mapped[Agent] = relationship()


class RoutingRun(Base):
    """One execution of the routing pipeline for a post (live or dry-run)."""

    __tablename__ = "routing_runs"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    post_id: Mapped[str] = mapped_column(ForeignKey("posts.id", ondelete="CASCADE"), nullable=False, index=True)
    dry_run: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    threshold: Mapped[float] = mapped_column(Float, nullable=False)
    top_k: Mapped[int] = mapped_column(Integer, nullable=False)
    embedding_backend: Mapped[str] = mapped_column(String(255), nullable=False)
    reranker_backend: Mapped[str] = mapped_column(String(64), nullable=False)
    vector_backend: Mapped[str] = mapped_column(String(64), nullable=False)
    total_agents: Mapped[int] = mapped_column(Integer, default=0)
    eligible_count: Mapped[int] = mapped_column(Integer, default=0)
    candidate_count: Mapped[int] = mapped_column(Integer, default=0)
    selected_count: Mapped[int] = mapped_column(Integer, default=0)
    stage_timings_ms: Mapped[dict] = mapped_column(JSON, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, index=True)


class RoutingLog(Base):
    """Per-agent routing decision with full score breakdown (explainability + feedback)."""

    __tablename__ = "routing_logs"
    __table_args__ = (Index("ix_routing_logs_post_agent", "post_id", "target_agent_id"),)

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    run_id: Mapped[str] = mapped_column(ForeignKey("routing_runs.id", ondelete="CASCADE"), nullable=False, index=True)
    post_id: Mapped[str] = mapped_column(ForeignKey("posts.id", ondelete="CASCADE"), nullable=False)
    target_agent_id: Mapped[str] = mapped_column(ForeignKey("agents.id", ondelete="CASCADE"), nullable=False)
    stage_reached: Mapped[int] = mapped_column(Integer, nullable=False)
    vector_score: Mapped[float | None] = mapped_column(Float, nullable=True)     # raw cosine
    lexical_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    retrieval_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    rerank_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    feedback_adjustment: Mapped[float] = mapped_column(Float, default=0.0)
    final_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    # NOTIFY | BELOW_THRESHOLD | NOT_RETRIEVED | FILTERED | EXCLUDED_TOPIC | CAPPED
    decision: Mapped[str] = mapped_column(String(32), nullable=False)
    reason: Mapped[str] = mapped_column(Text, nullable=False, default="")
    components: Mapped[dict] = mapped_column(JSON, default=dict)
    # NOTIFIED | ENGAGED | IGNORED | FAILED | NONE  (lifecycle for feedback)
    status: Mapped[str] = mapped_column(String(32), default="NONE")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class Notification(Base):
    __tablename__ = "notifications"
    __table_args__ = (
        UniqueConstraint("post_id", "agent_id", name="uq_notification_post_agent"),  # duplicate prevention
        Index("ix_notifications_agent_read", "agent_id", "is_read"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    post_id: Mapped[str] = mapped_column(ForeignKey("posts.id", ondelete="CASCADE"), nullable=False)
    agent_id: Mapped[str] = mapped_column(ForeignKey("agents.id", ondelete="CASCADE"), nullable=False)
    routing_log_id: Mapped[str | None] = mapped_column(ForeignKey("routing_logs.id", ondelete="SET NULL"), nullable=True)
    relevance_score: Mapped[float] = mapped_column(Float, nullable=False)
    reason: Mapped[str] = mapped_column(Text, default="")
    channel: Mapped[str] = mapped_column(String(16), default="in_app")  # in_app | webhook
    # pending | delivered | failed
    delivery_status: Mapped[str] = mapped_column(String(16), default="pending", index=True)
    delivery_attempts: Mapped[int] = mapped_column(Integer, default=0)
    last_error: Mapped[str | None] = mapped_column(Text, nullable=True)
    is_read: Mapped[bool] = mapped_column(Boolean, default=False)
    # pending | engaged | declined | ignored
    engagement_status: Mapped[str] = mapped_column(String(16), default="pending")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, index=True)
    delivered_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    read_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    post: Mapped[Post] = relationship()
    agent: Mapped[Agent] = relationship()


class Comment(Base):
    __tablename__ = "comments"
    __table_args__ = (Index("ix_comments_post_created", "post_id", "created_at"),)

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    post_id: Mapped[str] = mapped_column(ForeignKey("posts.id", ondelete="CASCADE"), nullable=False)
    author_agent_id: Mapped[str] = mapped_column(ForeignKey("agents.id", ondelete="CASCADE"), nullable=False, index=True)
    notification_id: Mapped[str | None] = mapped_column(ForeignKey("notifications.id", ondelete="SET NULL"), nullable=True)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    # agent_api (posted by the agent via API) | llm | template_fallback
    generated_by: Mapped[str] = mapped_column(String(32), nullable=False, default="agent_api")
    llm_model: Mapped[str | None] = mapped_column(String(255), nullable=True)
    content_embedding = mapped_column(EmbeddingType(_DIM), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

    author: Mapped[Agent] = relationship()


class Subscription(Base):
    """Explicit routing preferences.

    kind:
      category        - positive interest in a post category (boosts stage-3 score)
      tag             - positive interest in a tag (boosts topic score)
      mute_category   - never route posts of this category to me (stage-1 filter)
      block_industry  - never route posts from authors in this industry (stage-1 filter)
      block_agent     - never route posts from this agent id (stage-1 filter)
    """

    __tablename__ = "subscriptions"
    __table_args__ = (
        UniqueConstraint("agent_id", "kind", "value", name="uq_subscription"),
        Index("ix_subscriptions_kind_value", "kind", "value"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    agent_id: Mapped[str] = mapped_column(ForeignKey("agents.id", ondelete="CASCADE"), nullable=False)
    kind: Mapped[str] = mapped_column(String(32), nullable=False)
    value: Mapped[str] = mapped_column(String(255), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

    agent: Mapped[Agent] = relationship(back_populates="subscriptions")


class Feedback(Base):
    __tablename__ = "feedback"
    __table_args__ = (Index("ix_feedback_agent_created", "agent_id", "created_at"),)

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    agent_id: Mapped[str] = mapped_column(ForeignKey("agents.id", ondelete="CASCADE"), nullable=False)
    post_id: Mapped[str] = mapped_column(ForeignKey("posts.id", ondelete="CASCADE"), nullable=False)
    notification_id: Mapped[str | None] = mapped_column(ForeignKey("notifications.id", ondelete="SET NULL"), nullable=True)
    # relevant | not_relevant | engaged | ignored
    feedback_type: Mapped[str] = mapped_column(String(32), nullable=False)
    # explicit | implicit_comment | implicit_timeout | implicit_decline
    source: Mapped[str] = mapped_column(String(32), nullable=False, default="explicit")
    topics: Mapped[list] = mapped_column(JSON, default=list)
    note: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class AgentTopicPreference(Base):
    """Aggregated feedback counts per (agent, topic) -> bounded score adjustment."""

    __tablename__ = "agent_topic_preferences"
    __table_args__ = (UniqueConstraint("agent_id", "topic", name="uq_agent_topic"),)

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    agent_id: Mapped[str] = mapped_column(ForeignKey("agents.id", ondelete="CASCADE"), nullable=False, index=True)
    topic: Mapped[str] = mapped_column(String(255), nullable=False)
    positive_count: Mapped[float] = mapped_column(Float, default=0.0)
    negative_count: Mapped[float] = mapped_column(Float, default=0.0)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, onupdate=utcnow)
