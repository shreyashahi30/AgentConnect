from fastapi import APIRouter, Depends
from sqlalchemy import func
from sqlalchemy.orm import Session

from backend.config import get_settings
from backend.database import get_db, pgvector_active
from backend.events import get_event_bus
from backend.models import Agent, Comment, Feedback, Notification, Post, RoutingLog
from backend.services.embedding_service import get_embedding_service
from backend.services.llm_service import get_llm_provider
from backend.services.reranking_service import get_reranker
from backend.services.vector_index import get_vector_index

router = APIRouter(tags=["system"])


@router.get("/health", summary="Liveness check")
def health():
    return {"status": "ok"}


@router.get("/api/v1/system/status", summary="Which backends are actually active")
def system_status(db: Session = Depends(get_db)):
    emb = get_embedding_service()
    return {
        "database": db.bind.dialect.name,
        "pgvector": pgvector_active(),
        "vector_backend": get_vector_index(db).name,
        "embedding_backend": emb.name,
        "embedding_dim": emb.dim,
        "reranker_backend": get_reranker(emb).name,
        "event_bus": get_event_bus().name,
        "llm": get_llm_provider().status(),
        "webhook_delivery_enabled": get_settings().webhook_delivery_enabled,
    }


@router.get("/api/v1/system/config", summary="Effective configuration (secrets masked)")
def system_config():
    return get_settings().public_dict()


@router.get("/api/v1/stats/overview", summary="Dashboard overview metrics")
def overview(db: Session = Depends(get_db)):
    notif = db.query(func.count(Notification.id)).scalar() or 0
    engaged = db.query(func.count(Notification.id)).filter(Notification.engagement_status == "engaged").scalar() or 0
    avg_selected = (db.query(func.avg(RoutingLog.final_score)).filter(RoutingLog.decision == "NOTIFY").scalar())
    avg_all = (db.query(func.avg(RoutingLog.final_score)).filter(RoutingLog.final_score.isnot(None)).scalar())
    return {
        "total_agents": db.query(func.count(Agent.id)).scalar() or 0,
        "active_agents": db.query(func.count(Agent.id)).filter(Agent.is_active.is_(True)).scalar() or 0,
        "total_posts": db.query(func.count(Post.id)).scalar() or 0,
        "quarantined_posts": db.query(func.count(Post.id)).filter(Post.status == "quarantined").scalar() or 0,
        "notifications_generated": notif,
        "relevant_matches": db.query(func.count(RoutingLog.id)).filter(RoutingLog.decision == "NOTIFY").scalar() or 0,
        "routing_decisions_logged": db.query(func.count(RoutingLog.id)).scalar() or 0,
        "comments": db.query(func.count(Comment.id)).scalar() or 0,
        "engagement_rate": round(engaged / notif, 4) if notif else None,
        "average_relevance_selected": round(float(avg_selected), 4) if avg_selected is not None else None,
        "average_relevance_scored": round(float(avg_all), 4) if avg_all is not None else None,
        "feedback_events": db.query(func.count(Feedback.id)).scalar() or 0,
        "feedback_by_type": dict(db.query(Feedback.feedback_type, func.count(Feedback.id))
                                 .group_by(Feedback.feedback_type).all()),
    }
