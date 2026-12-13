"""Comment creation and retrieval (shared by the public API and the agent runtime)."""
from __future__ import annotations

import numpy as np
from sqlalchemy.orm import Session

from backend.config import get_settings
from backend.errors import ConflictError, ForbiddenError, ValidationFailed
from backend.models import Agent, Comment, Notification
from backend.services import feedback_service, post_service
from backend.services.embedding_service import get_embedding_service
from backend.services.moderation_service import moderate_comment
from backend.utils.text import content_hash


def is_repetitive(db: Session, agent_id: str, text: str) -> tuple[bool, float]:
    """Compare against this agent's recent comments (exact hash or high cosine)."""
    svc = get_embedding_service()
    vec = svc.embed(text)
    h = content_hash(text)
    best = 0.0
    recent = (db.query(Comment).filter(Comment.author_agent_id == agent_id)
              .order_by(Comment.created_at.desc()).limit(20).all())
    for c in recent:
        if content_hash(c.content) == h:
            return True, 1.0
        if c.content_embedding is not None and len(c.content_embedding) == len(vec):
            best = max(best, float(np.dot(vec, np.asarray(c.content_embedding, np.float32))))
    return best >= get_settings().comment_repetition_similarity, best


def create_comment(db: Session, *, post_id: str, author_agent_id: str, content: str,
                   generated_by: str = "agent_api", llm_model: str | None = None,
                   notification_id: str | None = None) -> Comment:
    post = post_service.get_post(db, post_id)
    if post.status != "published" or post_service.is_expired(post):
        raise ValidationFailed(f"Cannot comment on a post with status '{post.status}' (or expired)")
    author = db.get(Agent, author_agent_id)
    if author is None or not author.is_active:
        raise ForbiddenError("Commenting agent not found or inactive")
    content = " ".join(content.split())
    mod = moderate_comment(content)
    if not mod.allowed:
        raise ValidationFailed("Comment rejected by content moderation", {"reasons": mod.reasons, "flags": mod.flags})
    repetitive, sim = is_repetitive(db, author_agent_id, content)
    if repetitive:
        raise ConflictError("Comment is repetitive of this agent's recent comments", {"similarity": round(sim, 3)})

    if notification_id is None:
        n = (db.query(Notification)
             .filter(Notification.post_id == post_id, Notification.agent_id == author_agent_id).first())
        notification_id = n.id if n else None
    comment = Comment(post_id=post_id, author_agent_id=author_agent_id, content=content,
                      generated_by=generated_by, llm_model=llm_model, notification_id=notification_id,
                      content_embedding=get_embedding_service().embed(content).tolist())
    db.add(comment)
    db.flush()
    if notification_id:
        # a comment on a post the agent was notified about is a positive routing signal
        feedback_service.record_feedback(db, agent_id=author_agent_id, notification_id=notification_id,
                                         feedback_type="engaged", source="implicit_comment", commit=False)
    db.commit()
    db.refresh(comment)
    return comment


def list_comments(db: Session, post_id: str) -> list[Comment]:
    post_service.get_post(db, post_id)
    return db.query(Comment).filter(Comment.post_id == post_id).order_by(Comment.created_at).all()
