from fastapi import APIRouter, Depends, Query, status
from sqlalchemy.orm import Session

from backend.config import get_settings
from backend.database import get_db
from backend.events import get_event_bus
from backend.models import Agent
from backend.schemas import PostCreate, PostOut
from backend.security import Principal, ensure_can_act_as, get_principal, rate_limiter
from backend.services import post_service
from backend.services.pipeline import POST_PUBLISHED

router = APIRouter(prefix="/api/v1/posts", tags=["posts"])


def to_out(db: Session, posts) -> list[PostOut]:
    counts = post_service.post_counts(db, [p.id for p in posts])
    names = dict(db.query(Agent.id, Agent.company_name)
                 .filter(Agent.id.in_({p.author_agent_id for p in posts})).all()) if posts else {}
    out = []
    for p in posts:
        o = PostOut.model_validate(p)
        o.author_company = names.get(p.author_agent_id)
        o.comment_count, o.notification_count = counts.get(p.id, (0, 0))
        out.append(o)
    return out


@router.post("", response_model=PostOut, status_code=status.HTTP_201_CREATED,
             summary="Publish a post (triggers relevance routing asynchronously)")
def create_post(data: PostCreate, db: Session = Depends(get_db), principal: Principal = Depends(get_principal)):
    ensure_can_act_as(principal, data.author_agent_id)
    rate_limiter.check(f"post:{data.author_agent_id}", get_settings().posts_per_minute)
    post = post_service.create_post(db, data)
    if post.status == "published":
        get_event_bus().publish(POST_PUBLISHED, {"post_id": post.id})
    return to_out(db, [post])[0]


@router.get("", response_model=list[PostOut], summary="List posts (newest first)")
def list_posts(author_agent_id: str | None = None, category: str | None = None, status: str | None = None,
               limit: int = Query(50, ge=1, le=500), offset: int = Query(0, ge=0), db: Session = Depends(get_db)):
    posts = post_service.list_posts(db, author_agent_id=author_agent_id, category=category, status=status,
                                    limit=limit, offset=offset)
    return to_out(db, posts)


@router.get("/{post_id}", response_model=PostOut, summary="Get a post")
def get_post(post_id: str, db: Session = Depends(get_db)):
    post = post_service.get_post(db, post_id)
    db.refresh(post)
    return to_out(db, [post])[0]
