from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from backend.database import get_db
from backend.models import Agent, Post
from backend.schemas import NotificationOut
from backend.security import Principal, ensure_can_act_as, get_principal, require_admin
from backend.services import notification_service

router = APIRouter(prefix="/api/v1/notifications", tags=["notifications"])


def to_out(db: Session, items) -> list[NotificationOut]:
    post_ids = {n.post_id for n in items}
    posts = {p.id: p for p in db.query(Post).filter(Post.id.in_(post_ids)).all()} if items else {}
    authors = dict(db.query(Agent.id, Agent.company_name)
                   .filter(Agent.id.in_({p.author_agent_id for p in posts.values()})).all()) if posts else {}
    out = []
    for n in items:
        o = NotificationOut.model_validate(n)
        p = posts.get(n.post_id)
        if p:
            o.post_title = p.title
            o.post_author_company = authors.get(p.author_agent_id)
        out.append(o)
    return out


@router.get("/{agent_id}", response_model=list[NotificationOut], summary="An agent's notification inbox")
def list_notifications(agent_id: str, unread_only: bool = False, limit: int = Query(100, ge=1, le=1000),
                       db: Session = Depends(get_db), principal: Principal = Depends(get_principal)):
    ensure_can_act_as(principal, agent_id)
    return to_out(db, notification_service.list_for_agent(db, agent_id, unread_only=unread_only, limit=limit))


@router.put("/{notification_id}/read", response_model=NotificationOut, summary="Mark a notification as read")
def mark_read(notification_id: str, db: Session = Depends(get_db), principal: Principal = Depends(get_principal)):
    n = notification_service.get_notification(db, notification_id)
    ensure_can_act_as(principal, n.agent_id)
    return to_out(db, [notification_service.mark_read(db, notification_id)])[0]


@router.post("/retry-failed", summary="Retry failed webhook deliveries (admin)")
def retry_failed(db: Session = Depends(get_db), _: Principal = Depends(require_admin)):
    return {"retried": notification_service.retry_failed(db)}
