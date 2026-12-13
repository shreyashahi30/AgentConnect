from fastapi import APIRouter, Body, Depends
from sqlalchemy.orm import Session

from backend.database import get_db
from backend.errors import NotFoundError, ValidationFailed
from backend.events import get_event_bus
from backend.schemas import EvaluateRequest, RoutingResult
from backend.security import Principal, ensure_can_act_as, get_principal
from backend.services import notification_service, post_service, relevance_engine
from backend.services.pipeline import NOTIFICATION_DELIVERED

router = APIRouter(prefix="/api/v1/relevance", tags=["relevance"])


@router.post("/evaluate/{post_id}", response_model=RoutingResult,
             summary="Run the 3-stage routing for a post and return every agent's decision")
def evaluate(post_id: str, req: EvaluateRequest = Body(default_factory=EvaluateRequest),
             db: Session = Depends(get_db), principal: Principal = Depends(get_principal)):
    post = post_service.get_post(db, post_id)
    ensure_can_act_as(principal, post.author_agent_id)
    if post.status != "published":
        raise ValidationFailed(f"Post status is '{post.status}'; only published posts can be routed")
    outcome = relevance_engine.route_post(db, post, dry_run=req.dry_run, threshold=req.threshold, top_k=req.top_k)
    if not req.dry_run:
        created = notification_service.create_notifications(db, post, outcome.selected)
        for n in created:
            notification_service.deliver_notification(db, n)
            if n.delivery_status == "delivered":
                get_event_bus().publish(NOTIFICATION_DELIVERED, {"notification_id": n.id})
    return relevance_engine.run_to_dict(db, outcome.run)


@router.get("/results/{post_id}", response_model=RoutingResult,
            summary="Latest routing result for a post (live runs preferred over dry runs)")
def results(post_id: str, include_dry_run: bool = True, db: Session = Depends(get_db)):
    post_service.get_post(db, post_id)
    run = relevance_engine.latest_run(db, post_id, include_dry_run=False)
    if run is None and include_dry_run:
        run = relevance_engine.latest_run(db, post_id, include_dry_run=True)
    if run is None:
        raise NotFoundError("No routing run yet for this post")
    return relevance_engine.run_to_dict(db, run)
