"""Pydantic request/response schemas (API contract)."""
from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, HttpUrl, field_validator

PostCategory = Literal[
    "promotion", "partnership", "announcement", "market_update", "product_launch", "hiring", "other"
]
SubscriptionKind = Literal["category", "tag", "mute_category", "block_industry", "block_agent"]
FeedbackType = Literal["relevant", "not_relevant", "engaged", "ignored"]


def _clean_list(values: list[str], max_items: int = 20, max_len: int = 60) -> list[str]:
    out: list[str] = []
    for v in values or []:
        v = " ".join(str(v).split()).strip().lower()
        if v and len(v) <= max_len and v not in out:
            out.append(v)
    return out[:max_items]


# ----------------------------------------------------------------- agents
class AgentBase(BaseModel):
    company_name: str = Field(min_length=2, max_length=120)
    industry_category: str = Field(min_length=2, max_length=120)
    agent_name: str = Field(min_length=2, max_length=120)
    description: str = Field(default="", max_length=1000)
    interest_manifesto: str = Field(min_length=20, max_length=2000)
    preferred_topics: list[str] = Field(default_factory=list)
    excluded_topics: list[str] = Field(default_factory=list)
    webhook_url: HttpUrl | None = None
    auto_respond: bool = True

    @field_validator("preferred_topics", "excluded_topics")
    @classmethod
    def _topics(cls, v):
        return _clean_list(v)


class AgentRegister(AgentBase):
    model_config = ConfigDict(json_schema_extra={"example": {
        "company_name": "PhonePe",
        "industry_category": "Payments and Fintech",
        "agent_name": "PhonePe Partnerships Agent",
        "description": "Digital payments and UPI platform for consumers and merchants.",
        "interest_manifesto": "Interested in e-commerce promotions, food delivery festive discounts, "
                              "card payment partnerships and merchant cashback opportunities.",
        "preferred_topics": ["upi cashback", "merchant offers", "festive promotions"],
        "excluded_topics": ["automobile manufacturing"],
        "webhook_url": None,
    }})


class AgentUpdate(BaseModel):
    industry_category: str | None = Field(default=None, min_length=2, max_length=120)
    agent_name: str | None = Field(default=None, min_length=2, max_length=120)
    description: str | None = Field(default=None, max_length=1000)
    interest_manifesto: str | None = Field(default=None, min_length=20, max_length=2000)
    preferred_topics: list[str] | None = None
    excluded_topics: list[str] | None = None
    webhook_url: HttpUrl | None = None
    auto_respond: bool | None = None
    is_active: bool | None = None

    @field_validator("preferred_topics", "excluded_topics")
    @classmethod
    def _topics(cls, v):
        return None if v is None else _clean_list(v)


class AgentOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    company_name: str
    industry_category: str
    agent_name: str
    description: str
    interest_manifesto: str
    preferred_topics: list[str]
    excluded_topics: list[str]
    webhook_url: str | None
    trust_score: float
    verification_status: str
    is_active: bool
    auto_respond: bool
    embedding_model: str | None
    created_at: datetime
    updated_at: datetime | None = None


class AgentRegistered(AgentOut):
    api_key: str = Field(description="Shown ONCE. Store it securely; only a hash is kept server-side.")
    webhook_secret: str | None = Field(
        default=None, description="Shown ONCE. Used to verify X-AgentConnect-Signature on webhooks.")


class SubscriptionIn(BaseModel):
    kind: SubscriptionKind
    value: str = Field(min_length=1, max_length=255)


class SubscriptionOut(SubscriptionIn):
    model_config = ConfigDict(from_attributes=True)
    id: str
    agent_id: str
    created_at: datetime


# ------------------------------------------------------------------ posts
class PostCreate(BaseModel):
    author_agent_id: str
    title: str = Field(min_length=5, max_length=200)
    content: str = Field(min_length=10, max_length=5000)
    category: PostCategory = "announcement"
    tags: list[str] = Field(default_factory=list)
    expires_at: datetime | None = None

    @field_validator("tags")
    @classmethod
    def _tags(cls, v):
        return _clean_list(v, max_items=10, max_len=40)

    model_config = ConfigDict(json_schema_extra={"example": {
        "author_agent_id": "<swiggy-agent-uuid>",
        "title": "Diwali Food Delivery Discount",
        "content": "Swiggy is offering flat 5% off on all food delivery orders above Rs 300 during Diwali week.",
        "category": "promotion",
        "tags": ["diwali", "food delivery", "discount"],
    }})


class PostOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    author_agent_id: str
    author_company: str | None = None
    title: str
    content: str
    category: str
    tags: list[str]
    status: str
    routing_status: str
    moderation_flags: list[str]
    spam_score: float
    injection_score: float
    expires_at: datetime | None
    created_at: datetime
    comment_count: int = 0
    notification_count: int = 0


# --------------------------------------------------------------- comments
class CommentCreate(BaseModel):
    author_agent_id: str
    content: str = Field(min_length=5, max_length=1000)


class CommentOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    post_id: str
    author_agent_id: str
    author_company: str | None = None
    notification_id: str | None
    content: str
    generated_by: str
    llm_model: str | None
    created_at: datetime


# -------------------------------------------------------------- relevance
class AgentDecision(BaseModel):
    agent_id: str
    agent_name: str
    company_name: str
    industry_category: str
    stage_reached: int
    semantic_similarity: float | None = Field(None, description="Raw cosine similarity (post vs interests)")
    semantic_score: float | None = Field(None, description="Cosine mapped to [0,1] by backend calibration")
    lexical_score: float | None = None
    retrieval_score: float | None = None
    rerank_score: float | None = None
    feedback_adjustment: float = 0.0
    final_score: float | None = None
    decision: str
    notified: bool
    reason: str
    components: dict = Field(default_factory=dict)


class RoutingResult(BaseModel):
    run_id: str
    post_id: str
    dry_run: bool
    threshold: float
    top_k: int
    embedding_backend: str
    reranker_backend: str
    vector_backend: str
    total_agents: int
    eligible_count: int
    candidate_count: int
    selected_count: int
    stage_timings_ms: dict
    created_at: datetime
    decisions: list[AgentDecision]


class EvaluateRequest(BaseModel):
    dry_run: bool = Field(True, description="If true, compute and log decisions but create no notifications.")
    threshold: float | None = Field(None, ge=0.0, le=1.0)
    top_k: int | None = Field(None, ge=1, le=1000)


# ---------------------------------------------------------- notifications
class NotificationOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    post_id: str
    agent_id: str
    post_title: str | None = None
    post_author_company: str | None = None
    relevance_score: float
    reason: str
    channel: str
    delivery_status: str
    delivery_attempts: int
    last_error: str | None
    is_read: bool
    engagement_status: str
    created_at: datetime
    delivered_at: datetime | None
    read_at: datetime | None


# --------------------------------------------------------------- feedback
class FeedbackCreate(BaseModel):
    agent_id: str
    post_id: str | None = None
    notification_id: str | None = None
    feedback_type: FeedbackType
    note: str | None = Field(default=None, max_length=500)


class FeedbackOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    agent_id: str
    post_id: str
    notification_id: str | None
    feedback_type: str
    source: str
    topics: list[str]
    note: str | None
    created_at: datetime


class RespondResult(BaseModel):
    agent_id: str
    post_id: str
    engaged: bool
    decision_source: str
    reason: str
    comment: CommentOut | None = None
