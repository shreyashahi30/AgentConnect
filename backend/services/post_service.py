"""Post creation (validation, moderation, duplicate detection) and retrieval."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
from sqlalchemy import func
from sqlalchemy.orm import Session

from backend.config import get_settings
from backend.errors import ConflictError, ForbiddenError, NotFoundError, ValidationFailed
from backend.models import Comment, Notification, Post, utcnow
from backend.schemas import PostCreate
from backend.services import agent_service
from backend.services.embedding_service import get_embedding_service, post_text
from backend.services.moderation_service import moderate_post
from backend.utils.text import content_hash


def _aware(dt: datetime | None) -> datetime | None:
    if dt is None:
        return None
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def create_post(db: Session, data: PostCreate) -> Post:
    settings = get_settings()
    author = agent_service.get_agent(db, data.author_agent_id)
    if not author.is_active:
        raise ForbiddenError("Author agent is deactivated")
    if author.trust_score < settings.min_author_trust:
        raise ForbiddenError(
            f"Author trust score {author.trust_score:.2f} is below the publishing minimum "
            f"{settings.min_author_trust:.2f}")
    expires_at = _aware(data.expires_at)
    if expires_at and expires_at <= utcnow():
        raise ValidationFailed("expires_at must be in the future")

    mod = moderate_post(data.title, data.content)
    if not mod.allowed:
        agent_service.adjust_trust(db, author, -settings.trust_penalty_flagged, reason="spam post rejected")
        db.commit()
        raise ValidationFailed("Post rejected by content moderation", {"reasons": mod.reasons, "flags": mod.flags})

    chash = content_hash(data.title, data.content)
    window_start = utcnow() - timedelta(hours=settings.duplicate_post_window_hours)
    exact = (db.query(Post.id)
             .filter(Post.author_agent_id == author.id, Post.content_hash == chash, Post.created_at >= window_start)
             .first())
    if exact:
        raise ConflictError("Duplicate post: identical content was published recently", {"post_id": exact[0]})

    svc = get_embedding_service()
    draft = Post(author_agent_id=author.id, title=data.title.strip(), content=data.content.strip(),
                 category=data.category, tags=data.tags)
    emb = svc.embed(post_text(draft))
    recent = (db.query(Post.id, Post.post_embedding)
              .filter(Post.author_agent_id == author.id, Post.created_at >= window_start,
                      Post.embedding_model == svc.name)
              .order_by(Post.created_at.desc()).limit(50).all())
    for pid, pemb in recent:
        if pemb is not None and float(np.dot(emb, np.asarray(pemb, dtype=np.float32))) >= settings.duplicate_post_similarity:
            raise ConflictError("Near-duplicate post: very similar content was published recently", {"post_id": pid})

    draft.post_embedding = emb.tolist()
    draft.embedding_model = svc.name
    draft.content_hash = chash
    draft.expires_at = expires_at
    draft.status = mod.status
    draft.moderation_flags = mod.flags
    draft.spam_score = mod.spam_score
    draft.injection_score = mod.injection_score
    draft.routing_status = "skipped" if mod.status == "quarantined" else "pending"
    if mod.status == "quarantined":
        agent_service.adjust_trust(db, author, -settings.trust_penalty_flagged, reason="post quarantined")
    db.add(draft)
    db.commit()
    db.refresh(draft)
    return draft


def get_post(db: Session, post_id: str) -> Post:
    post = db.get(Post, post_id)
    if post is None:
        raise NotFoundError(f"Post {post_id} not found")
    return post


def is_expired(post: Post) -> bool:
    exp = _aware(post.expires_at)
    return bool(exp and exp <= utcnow())


def list_posts(db: Session, *, author_agent_id: str | None = None, category: str | None = None,
               status: str | None = None, limit: int = 50, offset: int = 0) -> list[Post]:
    q = db.query(Post)
    if author_agent_id:
        q = q.filter(Post.author_agent_id == author_agent_id)
    if category:
        q = q.filter(Post.category == category)
    if status:
        q = q.filter(Post.status == status)
    return q.order_by(Post.created_at.desc()).offset(offset).limit(limit).all()


def post_counts(db: Session, post_ids: list[str]) -> dict[str, tuple[int, int]]:
    if not post_ids:
        return {}
    comments = dict(db.query(Comment.post_id, func.count(Comment.id))
                    .filter(Comment.post_id.in_(post_ids)).group_by(Comment.post_id).all())
    notifs = dict(db.query(Notification.post_id, func.count(Notification.id))
                  .filter(Notification.post_id.in_(post_ids)).group_by(Notification.post_id).all())
    return {pid: (comments.get(pid, 0), notifs.get(pid, 0)) for pid in post_ids}
