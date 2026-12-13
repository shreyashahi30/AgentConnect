"""Event handlers that wire the pipeline together.

post.published  -> route (3 stages) -> create notifications -> deliver -> notification.delivered
notification.delivered -> agent runtime decides whether to engage -> comment + feedback
"""
from __future__ import annotations

import logging

from backend.database import SessionLocal
from backend.models import Notification, Post
from backend.services import agent_runtime, notification_service, post_service, relevance_engine

logger = logging.getLogger(__name__)

POST_PUBLISHED = "post.published"
NOTIFICATION_DELIVERED = "notification.delivered"


def handle_post_published(event_type: str, payload: dict) -> None:
    from backend.events import get_event_bus

    db = SessionLocal()
    try:
        post = db.get(Post, payload["post_id"])
        if post is None:
            return
        if post.status != "published" or post_service.is_expired(post):
            post.routing_status = "skipped"
            db.commit()
            return
        if post.routing_status == "routed":  # idempotency for at-least-once delivery
            return
        post.routing_status = "routing"
        db.commit()
        try:
            outcome = relevance_engine.route_post(db, post, dry_run=False)
        except Exception:
            db.rollback()
            post = db.get(Post, payload["post_id"])
            post.routing_status = "failed"
            db.commit()
            raise
        created = notification_service.create_notifications(db, post, outcome.selected)
        bus = get_event_bus()
        for n in created:
            notification_service.deliver_notification(db, n)
            if n.delivery_status == "delivered":
                bus.publish(NOTIFICATION_DELIVERED, {"notification_id": n.id})
        logger.info("Post %s routed: %d eligible, %d candidates, %d notified",
                    post.id, outcome.run.eligible_count, outcome.run.candidate_count, len(created))
    finally:
        db.close()


def handle_notification_delivered(event_type: str, payload: dict) -> None:
    db = SessionLocal()
    try:
        n = db.get(Notification, payload["notification_id"])
        if n is None or n.engagement_status != "pending":
            return
        result = agent_runtime.respond_to_post(db, n.agent_id, n.post_id, require_auto=True)
        logger.info("Agent %s on post %s: engaged=%s via %s (%s)", n.agent_id, n.post_id,
                    result.engaged, result.decision_source, result.reason)
    finally:
        db.close()


def register_handlers(bus) -> None:
    bus.subscribe(POST_PUBLISHED, handle_post_published)
    bus.subscribe(NOTIFICATION_DELIVERED, handle_notification_delivered)
