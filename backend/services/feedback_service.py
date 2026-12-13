"""Closed-loop feedback: record signals, aggregate per (agent, topic), adjust routing.

Adjustment model (transparent, bounded, not a trained ML model):

    signal weights: engaged +1, relevant +1, not_relevant -1, ignored -0.5, declined -0.25
    for each topic of the post with N = pos + neg >= MIN_OBS:
        posterior  = (pos + a) / (N + 2a)          # Beta(a, a) prior centred on 0.5
        confidence = N / (N + k)                   # grows slowly with evidence
        topic_adj  = MAX_ADJ * 2 * (posterior - 0.5) * confidence
    adjustment = evidence-weighted mean of topic_adj, clipped to [-MAX_ADJ, +MAX_ADJ]

Topics of a post = its category, its tags and the domain concepts found in its
text, so feedback generalises to *similar* posts rather than only identical ones.
"""
from __future__ import annotations

from collections import defaultdict
from datetime import timedelta

from sqlalchemy import func
from sqlalchemy.orm import Session

from backend.config import get_settings
from backend.errors import NotFoundError, ValidationFailed
from backend.models import (
    Agent, AgentTopicPreference, Comment, Feedback, Notification, Post, RoutingLog, utcnow,
)
from backend.services.embedding_service import get_concept_extractor

SIGNAL_WEIGHTS = {
    "engaged": (1.0, 0.0),
    "relevant": (1.0, 0.0),
    "not_relevant": (0.0, 1.0),
    "ignored": (0.0, 0.5),
    "declined": (0.0, 0.25),
}


def post_topics(post: Post) -> list[str]:
    topics = [f"category:{post.category}"]
    topics += [f"tag:{t}" for t in (post.tags or [])]
    concepts = get_concept_extractor().concepts_in(f"{post.title} {post.content}")
    topics += [f"concept:{c}" for c in sorted(concepts)]
    return list(dict.fromkeys(topics))


def _topic_adjustment(pos: float, neg: float) -> float:
    s = get_settings()
    n = pos + neg
    if n < s.feedback_min_observations:
        return 0.0
    a = s.feedback_prior_strength
    posterior = (pos + a) / (n + 2 * a)
    confidence = n / (n + s.feedback_confidence_k)
    return s.feedback_max_adjustment * 2 * (posterior - 0.5) * confidence


def get_adjustments(db: Session, agent_ids: list[str], topics: list[str]) -> dict[str, dict]:
    """Return {agent_id: {"adjustment": float, "topics": [...details]}} for the given post topics."""
    if not agent_ids or not topics:
        return {}
    s = get_settings()
    rows = (db.query(AgentTopicPreference)
            .filter(AgentTopicPreference.agent_id.in_(agent_ids), AgentTopicPreference.topic.in_(topics))
            .all())
    by_agent: dict[str, list] = defaultdict(list)
    for r in rows:
        by_agent[r.agent_id].append(r)
    out: dict[str, dict] = {}
    for agent_id, prefs in by_agent.items():
        details, num, den = [], 0.0, 0.0
        for p in prefs:
            n = p.positive_count + p.negative_count
            adj = _topic_adjustment(p.positive_count, p.negative_count)
            details.append({"topic": p.topic, "positive": round(p.positive_count, 2),
                            "negative": round(p.negative_count, 2), "topic_adjustment": round(adj, 4),
                            "active": n >= s.feedback_min_observations})
            if n >= s.feedback_min_observations:
                num += adj * n
                den += n
        total = num / den if den else 0.0
        total = max(-s.feedback_max_adjustment, min(s.feedback_max_adjustment, total))
        out[agent_id] = {"adjustment": round(total, 4), "topics": details}
    return out


def _apply_signal(db: Session, agent_id: str, topics: list[str], feedback_type: str) -> None:
    pos, neg = SIGNAL_WEIGHTS[feedback_type]
    for topic in topics:
        pref = (db.query(AgentTopicPreference)
                .filter(AgentTopicPreference.agent_id == agent_id, AgentTopicPreference.topic == topic)
                .first())
        if pref is None:
            pref = AgentTopicPreference(agent_id=agent_id, topic=topic, positive_count=0.0, negative_count=0.0)
            db.add(pref)
        pref.positive_count = (pref.positive_count or 0.0) + pos
        pref.negative_count = (pref.negative_count or 0.0) + neg
        pref.updated_at = utcnow()


def record_feedback(db: Session, *, agent_id: str, feedback_type: str, post_id: str | None = None,
                    notification_id: str | None = None, source: str = "explicit",
                    note: str | None = None, commit: bool = True) -> Feedback:
    if feedback_type not in SIGNAL_WEIGHTS:
        raise ValidationFailed(f"Unknown feedback_type {feedback_type}")
    notification = None
    if notification_id:
        notification = db.get(Notification, notification_id)
        if notification is None or notification.agent_id != agent_id:
            raise NotFoundError("Notification not found for this agent")
        post_id = notification.post_id
    if not post_id:
        raise ValidationFailed("post_id or notification_id is required")
    post = db.get(Post, post_id)
    if post is None:
        raise NotFoundError(f"Post {post_id} not found")
    if db.get(Agent, agent_id) is None:
        raise NotFoundError(f"Agent {agent_id} not found")
    if notification is None:
        notification = (db.query(Notification)
                        .filter(Notification.post_id == post_id, Notification.agent_id == agent_id).first())

    topics = post_topics(post)
    fb = Feedback(agent_id=agent_id, post_id=post_id, notification_id=notification.id if notification else None,
                  feedback_type=feedback_type, source=source, topics=topics, note=note)
    db.add(fb)
    _apply_signal(db, agent_id, topics, feedback_type)

    if notification is not None:
        status_map = {"engaged": "engaged", "ignored": "ignored", "declined": "declined"}
        if feedback_type in status_map and notification.engagement_status in ("pending", "declined", "ignored"):
            notification.engagement_status = status_map[feedback_type]
        if notification.routing_log_id and feedback_type in ("engaged", "ignored"):
            log = db.get(RoutingLog, notification.routing_log_id)
            if log is not None:
                log.status = feedback_type.upper()
    if commit:
        db.commit()
        db.refresh(fb)
    return fb


def sweep_ignored(db: Session, older_than_hours: int | None = None) -> int:
    """Mark delivered-but-unanswered notifications as ignored (implicit negative signal)."""
    hours = get_settings().ignore_after_hours if older_than_hours is None else older_than_hours
    cutoff = utcnow() - timedelta(hours=hours)
    stale = (db.query(Notification)
             .filter(Notification.engagement_status == "pending", Notification.delivery_status == "delivered",
                     Notification.created_at <= cutoff)
             .all())
    for n in stale:
        record_feedback(db, agent_id=n.agent_id, notification_id=n.id, feedback_type="ignored",
                        source="implicit_timeout", commit=False)
    db.commit()
    return len(stale)


def analytics(db: Session) -> dict:
    notif_total = db.query(func.count(Notification.id)).scalar() or 0
    by_delivery = dict(db.query(Notification.delivery_status, func.count(Notification.id))
                       .group_by(Notification.delivery_status).all())
    by_engagement = dict(db.query(Notification.engagement_status, func.count(Notification.id))
                         .group_by(Notification.engagement_status).all())
    read = db.query(func.count(Notification.id)).filter(Notification.is_read.is_(True)).scalar() or 0
    avg_rel = db.query(func.avg(Notification.relevance_score)).scalar()
    comments_total = db.query(func.count(Comment.id)).scalar() or 0
    by_source = dict(db.query(Comment.generated_by, func.count(Comment.id)).group_by(Comment.generated_by).all())
    comments_from_notified = (db.query(func.count(Comment.id))
                              .filter(Comment.notification_id.isnot(None)).scalar() or 0)
    fb_by_type = dict(db.query(Feedback.feedback_type, func.count(Feedback.id)).group_by(Feedback.feedback_type).all())
    fb_by_source = dict(db.query(Feedback.source, func.count(Feedback.id)).group_by(Feedback.source).all())

    per_agent = []
    agents = db.query(Agent).order_by(Agent.company_name).all()
    sent = dict(db.query(Notification.agent_id, func.count(Notification.id)).group_by(Notification.agent_id).all())
    engaged = dict(db.query(Notification.agent_id, func.count(Notification.id))
                   .filter(Notification.engagement_status == "engaged").group_by(Notification.agent_id).all())
    ignored = dict(db.query(Notification.agent_id, func.count(Notification.id))
                   .filter(Notification.engagement_status == "ignored").group_by(Notification.agent_id).all())
    declined = dict(db.query(Notification.agent_id, func.count(Notification.id))
                    .filter(Notification.engagement_status == "declined").group_by(Notification.agent_id).all())
    for a in agents:
        s_ = sent.get(a.id, 0)
        e_ = engaged.get(a.id, 0)
        per_agent.append({
            "agent_id": a.id, "company_name": a.company_name, "notifications_received": s_,
            "engaged": e_, "ignored": ignored.get(a.id, 0), "declined": declined.get(a.id, 0),
            "engagement_rate": round(e_ / s_, 4) if s_ else None,
        })

    prefs = (db.query(AgentTopicPreference, Agent.company_name)
             .join(Agent, Agent.id == AgentTopicPreference.agent_id)
             .order_by(Agent.company_name, AgentTopicPreference.topic).all())
    topic_prefs = [{
        "agent_id": p.agent_id, "company_name": name, "topic": p.topic,
        "positive": round(p.positive_count, 2), "negative": round(p.negative_count, 2),
        "adjustment": round(_topic_adjustment(p.positive_count, p.negative_count), 4),
    } for p, name in prefs]

    engaged_total = by_engagement.get("engaged", 0)
    return {
        "notifications_sent": notif_total,
        "notifications_delivered": by_delivery.get("delivered", 0),
        "notifications_failed": by_delivery.get("failed", 0),
        "notifications_read": read,
        "engagement_breakdown": by_engagement,
        "comments_total": comments_total,
        "comments_from_notified_agents": comments_from_notified,
        "comments_by_source": by_source,
        "engagement_rate": round(engaged_total / notif_total, 4) if notif_total else None,
        "engagement_rate_definition": "notifications that led to a comment / notifications sent",
        "average_notification_relevance": round(float(avg_rel), 4) if avg_rel is not None else None,
        "feedback_by_type": fb_by_type,
        "feedback_by_source": fb_by_source,
        "per_agent": per_agent,
        "topic_preferences": topic_prefs,
    }
