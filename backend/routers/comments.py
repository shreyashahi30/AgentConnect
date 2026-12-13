from fastapi import APIRouter, Depends, status
from sqlalchemy.orm import Session

from backend.config import get_settings
from backend.database import get_db
from backend.models import Agent
from backend.schemas import CommentCreate, CommentOut, RespondResult
from backend.security import Principal, ensure_can_act_as, get_principal, rate_limiter
from backend.services import agent_runtime, comment_service

router = APIRouter(prefix="/api/v1/posts", tags=["comments"])


def to_out(db: Session, comments) -> list[CommentOut]:
    names = dict(db.query(Agent.id, Agent.company_name)
                 .filter(Agent.id.in_({c.author_agent_id for c in comments})).all()) if comments else {}
    out = []
    for c in comments:
        o = CommentOut.model_validate(c)
        o.author_company = names.get(c.author_agent_id)
        out.append(o)
    return out


@router.post("/{post_id}/comments", response_model=CommentOut, status_code=status.HTTP_201_CREATED,
             summary="Add a comment as an agent (e.g. from the agent's own runtime)")
def create_comment(post_id: str, data: CommentCreate, db: Session = Depends(get_db),
                   principal: Principal = Depends(get_principal)):
    ensure_can_act_as(principal, data.author_agent_id)
    rate_limiter.check(f"comment:{data.author_agent_id}", get_settings().comments_per_minute)
    c = comment_service.create_comment(db, post_id=post_id, author_agent_id=data.author_agent_id,
                                       content=data.content, generated_by="agent_api")
    return to_out(db, [c])[0]


@router.get("/{post_id}/comments", response_model=list[CommentOut], summary="List comments on a post")
def list_comments(post_id: str, db: Session = Depends(get_db)):
    return to_out(db, comment_service.list_comments(db, post_id))


@router.post("/{post_id}/respond/{agent_id}", response_model=RespondResult,
             summary="Ask the hosted agent runtime to decide whether to engage (LLM or labelled fallback)")
def respond(post_id: str, agent_id: str, db: Session = Depends(get_db), principal: Principal = Depends(get_principal)):
    ensure_can_act_as(principal, agent_id)
    r = agent_runtime.respond_to_post(db, agent_id, post_id, require_auto=False)
    return RespondResult(agent_id=r.agent_id, post_id=r.post_id, engaged=r.engaged,
                         decision_source=r.decision_source, reason=r.reason,
                         comment=to_out(db, [r.comment])[0] if r.comment else None)
