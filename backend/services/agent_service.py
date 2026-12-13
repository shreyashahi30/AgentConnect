"""Agent registration, profile management, subscriptions and embedding upkeep."""
from __future__ import annotations

import logging

from sqlalchemy import or_
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from backend.config import get_settings
from backend.errors import ConflictError, NotFoundError, ValidationFailed
from backend.models import Agent, Subscription, utcnow
from backend.schemas import AgentRegister, AgentUpdate, SubscriptionIn
from backend.security import derive_webhook_secret, generate_api_key, hash_api_key
from backend.services.embedding_service import (
    agent_industry_text, agent_interest_text, get_embedding_service,
)
from backend.services.moderation_service import detect_injection
from backend.utils.text import normalize_company_key

logger = logging.getLogger(__name__)


def _embed_agents(agents: list[Agent]) -> None:
    """Batch-embed interests and industries for several agents at once."""
    if not agents:
        return
    svc = get_embedding_service()
    interest = svc.embed_many([agent_interest_text(a) for a in agents])
    industry = svc.embed_many([agent_industry_text(a) for a in agents])
    for a, iv, dv in zip(agents, interest, industry):
        a.interest_embedding = iv.tolist()
        a.industry_embedding = dv.tolist()
        a.embedding_model = svc.name


def _validate_profile_text(*texts: str) -> None:
    for t in texts:
        score, hits = detect_injection(t or "")
        if score > 0:
            raise ValidationFailed("Agent profile contains instruction-like content", {"patterns": hits})


def register_agent(db: Session, data: AgentRegister) -> tuple[Agent, str, str | None]:
    key = normalize_company_key(data.company_name)
    if not key:
        raise ValidationFailed("company_name must contain letters or digits")
    if db.query(Agent.id).filter(Agent.company_key == key).first():
        raise ConflictError(f"An agent for company '{data.company_name}' is already registered")
    _validate_profile_text(data.interest_manifesto, data.description, data.agent_name)
    api_key = generate_api_key()
    agent = Agent(
        company_name=data.company_name.strip(),
        company_key=key,
        industry_category=data.industry_category.strip(),
        agent_name=data.agent_name.strip(),
        description=data.description.strip(),
        interest_manifesto=data.interest_manifesto.strip(),
        preferred_topics=data.preferred_topics,
        excluded_topics=data.excluded_topics,
        webhook_url=str(data.webhook_url) if data.webhook_url else None,
        auto_respond=data.auto_respond,
        trust_score=get_settings().initial_trust_score,
        verification_status="self_registered",
        api_key_hash=hash_api_key(api_key),
    )
    _embed_agents([agent])
    db.add(agent)
    try:
        db.commit()
    except IntegrityError as exc:  # race on unique company_key
        db.rollback()
        raise ConflictError(f"An agent for company '{data.company_name}' is already registered") from exc
    db.refresh(agent)
    secret = derive_webhook_secret(agent.id) if agent.webhook_url else None
    return agent, api_key, secret


def get_agent(db: Session, agent_id: str) -> Agent:
    agent = db.get(Agent, agent_id)
    if agent is None:
        raise NotFoundError(f"Agent {agent_id} not found")
    return agent


def list_agents(db: Session, *, active: bool | None = None, industry: str | None = None,
                search: str | None = None, limit: int = 100, offset: int = 0) -> list[Agent]:
    q = db.query(Agent)
    if active is not None:
        q = q.filter(Agent.is_active == active)
    if industry:
        q = q.filter(Agent.industry_category.ilike(f"%{industry}%"))
    if search:
        like = f"%{search}%"
        q = q.filter(or_(Agent.company_name.ilike(like), Agent.agent_name.ilike(like),
                         Agent.interest_manifesto.ilike(like)))
    return q.order_by(Agent.created_at).offset(offset).limit(limit).all()


def update_agent(db: Session, agent_id: str, data: AgentUpdate, *, allow_status_change: bool) -> Agent:
    agent = get_agent(db, agent_id)
    changes = data.model_dump(exclude_unset=True)
    if "is_active" in changes and not allow_status_change and changes["is_active"] and not agent.is_active:
        raise ValidationFailed("Only an admin can reactivate an agent")
    _validate_profile_text(changes.get("interest_manifesto", ""), changes.get("description", ""))
    reembed = False
    for field, value in changes.items():
        if field == "webhook_url":
            value = str(value) if value else None
        if field in {"interest_manifesto", "preferred_topics", "industry_category", "description"}:
            reembed = True
        if field == "is_active":
            agent.deactivated_at = None if value else utcnow()
        setattr(agent, field, value)
    if reembed:
        _embed_agents([agent])
    db.commit()
    db.refresh(agent)
    return agent


def deactivate_agent(db: Session, agent_id: str) -> Agent:
    agent = get_agent(db, agent_id)
    agent.is_active = False
    agent.deactivated_at = utcnow()
    db.commit()
    db.refresh(agent)
    return agent


def adjust_trust(db: Session, agent: Agent, delta: float, *, reason: str) -> None:
    old = agent.trust_score
    agent.trust_score = max(0.0, min(1.0, agent.trust_score + delta))
    logger.info("Trust for %s: %.2f -> %.2f (%s)", agent.company_name, old, agent.trust_score, reason)


def add_subscription(db: Session, agent_id: str, data: SubscriptionIn) -> Subscription:
    get_agent(db, agent_id)
    value = " ".join(data.value.split()).strip()
    if data.kind != "block_agent":
        value = value.lower()
    sub = Subscription(agent_id=agent_id, kind=data.kind, value=value)
    db.add(sub)
    try:
        db.commit()
    except IntegrityError as exc:
        db.rollback()
        raise ConflictError("Subscription already exists") from exc
    db.refresh(sub)
    return sub


def list_subscriptions(db: Session, agent_id: str) -> list[Subscription]:
    get_agent(db, agent_id)
    return db.query(Subscription).filter(Subscription.agent_id == agent_id).order_by(Subscription.created_at).all()


def delete_subscription(db: Session, agent_id: str, subscription_id: str) -> None:
    sub = db.get(Subscription, subscription_id)
    if sub is None or sub.agent_id != agent_id:
        raise NotFoundError("Subscription not found")
    db.delete(sub)
    db.commit()


def reembed_stale_agents(db: Session, batch_size: int = 256) -> int:
    """Re-embed agents whose vectors came from a different embedding backend."""
    name = get_embedding_service().name
    count = 0
    while True:
        stale = (db.query(Agent)
                 .filter(or_(Agent.embedding_model.is_(None), Agent.embedding_model != name))
                 .limit(batch_size).all())
        if not stale:
            break
        _embed_agents(stale)
        db.commit()
        count += len(stale)
    if count:
        logger.info("Re-embedded %d agents with %s", count, name)
    return count
