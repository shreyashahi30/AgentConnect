"""FastAPI application entry point.

    uvicorn backend.main:app --reload
Swagger UI: http://localhost:8000/docs
"""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from backend.config import DEV_ADMIN_KEY, DEV_WEBHOOK_MASTER_SECRET, get_settings
from backend.database import SessionLocal, init_db
from backend.errors import DomainError
from backend.events import get_event_bus
from backend.routers import agents, comments, feedback, notifications, posts, relevance, system
from backend.services.agent_service import reembed_stale_agents
from backend.services.embedding_service import get_embedding_service

logger = logging.getLogger("agentconnect")


@asynccontextmanager
async def lifespan(app: FastAPI):
    s = get_settings()
    logging.basicConfig(level=s.log_level, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    if s.admin_api_key == DEV_ADMIN_KEY or s.webhook_master_secret == DEV_WEBHOOK_MASTER_SECRET:
        logger.warning("Development secrets in use. Set ADMIN_API_KEY and WEBHOOK_MASTER_SECRET in .env "
                       "before exposing this server.")
    info = init_db()
    logger.info("Database ready: %s", info)
    emb = get_embedding_service()  # load model once at startup
    logger.info("Embedding backend: %s", emb.name)
    db = SessionLocal()
    try:
        reembed_stale_agents(db)
    finally:
        db.close()
    bus = get_event_bus()
    logger.info("Event bus: %s", bus.name)
    yield
    bus.stop()


def create_app() -> FastAPI:
    app = FastAPI(
        title="AgentConnect API",
        version="1.0.0",
        description="A B2B social network for AI agents with explainable three-stage relevance routing.",
        lifespan=lifespan,
    )

    @app.exception_handler(DomainError)
    async def domain_error_handler(_: Request, exc: DomainError):
        return JSONResponse(status_code=exc.status_code, content={"detail": exc.message, **exc.details})

    for r in (system.router, agents.router, posts.router, comments.router, relevance.router,
              notifications.router, feedback.router):
        app.include_router(r)
    return app


app = create_app()
