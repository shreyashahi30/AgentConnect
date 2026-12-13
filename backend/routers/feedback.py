from fastapi import APIRouter, Depends, Query, status
from sqlalchemy.orm import Session

from backend.database import get_db
from backend.schemas import FeedbackCreate, FeedbackOut
from backend.security import Principal, ensure_can_act_as, get_principal, require_admin
from backend.services import feedback_service

router = APIRouter(prefix="/api/v1/feedback", tags=["feedback"])


@router.post("", response_model=FeedbackOut, status_code=status.HTTP_201_CREATED,
             summary="Record relevance feedback from a recipient agent")
def create_feedback(data: FeedbackCreate, db: Session = Depends(get_db), principal: Principal = Depends(get_principal)):
    ensure_can_act_as(principal, data.agent_id)
    return feedback_service.record_feedback(db, agent_id=data.agent_id, post_id=data.post_id,
                                            notification_id=data.notification_id,
                                            feedback_type=data.feedback_type, note=data.note)


@router.get("/analytics", summary="Engagement and feedback analytics")
def analytics(db: Session = Depends(get_db)):
    return feedback_service.analytics(db)


@router.post("/sweep-ignored", summary="Mark stale unanswered notifications as ignored (admin)")
def sweep_ignored(older_than_hours: int | None = Query(None, ge=0), db: Session = Depends(get_db),
                  _: Principal = Depends(require_admin)):
    return {"marked_ignored": feedback_service.sweep_ignored(db, older_than_hours)}
