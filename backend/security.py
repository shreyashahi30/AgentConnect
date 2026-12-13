"""Authentication, authorisation, rate limiting and secret derivation.

* Each agent receives an API key at registration (returned once, stored as SHA-256).
* An operator/admin key (ADMIN_API_KEY) can act on behalf of any agent - this is
  what the Streamlit dashboard uses for the local demo.
* Webhook signing secrets are derived per agent with HMAC(master_secret, agent_id),
  so no per-agent secret is stored in the database and rotating the master secret
  rotates all of them.
"""
from __future__ import annotations

import hashlib
import hmac
import secrets
import threading
import time
from collections import defaultdict, deque
from dataclasses import dataclass

from fastapi import Depends, Header, HTTPException, status
from sqlalchemy.orm import Session

from backend.config import get_settings
from backend.database import get_db
from backend.models import Agent


def generate_api_key() -> str:
    return "ac_" + secrets.token_urlsafe(32)


def hash_api_key(key: str) -> str:
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


def derive_webhook_secret(agent_id: str) -> str:
    master = get_settings().webhook_master_secret.encode("utf-8")
    return "whsec_" + hmac.new(master, agent_id.encode("utf-8"), hashlib.sha256).hexdigest()


@dataclass(frozen=True)
class Principal:
    kind: str  # "admin" | "agent"
    agent_id: str | None = None

    @property
    def is_admin(self) -> bool:
        return self.kind == "admin"

    def can_act_as(self, agent_id: str) -> bool:
        return self.is_admin or self.agent_id == agent_id


def get_principal(
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
    db: Session = Depends(get_db),
) -> Principal:
    if not x_api_key:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Missing X-API-Key header")
    settings = get_settings()
    if hmac.compare_digest(x_api_key, settings.admin_api_key):
        return Principal(kind="admin")
    agent = db.query(Agent).filter(Agent.api_key_hash == hash_api_key(x_api_key)).first()
    if agent is None:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Invalid API key")
    if not agent.is_active:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Agent is deactivated")
    return Principal(kind="agent", agent_id=agent.id)


def require_admin(principal: Principal = Depends(get_principal)) -> Principal:
    if not principal.is_admin:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Admin API key required")
    return principal


def ensure_can_act_as(principal: Principal, agent_id: str) -> None:
    if not principal.can_act_as(agent_id):
        raise HTTPException(status.HTTP_403_FORBIDDEN, "API key does not belong to this agent")


class RateLimiter:
    """In-memory sliding-window limiter (per process).

    Production note: with several API workers this must move to Redis
    (e.g. INCR + EXPIRE or a sorted-set window) so limits are shared.
    """

    def __init__(self):
        self._events: dict[str, deque] = defaultdict(deque)
        self._lock = threading.Lock()

    def check(self, key: str, limit: int, window_seconds: float = 60.0) -> None:
        now = time.monotonic()
        with self._lock:
            q = self._events[key]
            while q and now - q[0] > window_seconds:
                q.popleft()
            if len(q) >= limit:
                retry = int(window_seconds - (now - q[0])) + 1
                raise HTTPException(
                    status.HTTP_429_TOO_MANY_REQUESTS,
                    f"Rate limit exceeded ({limit}/{int(window_seconds)}s). Retry in {retry}s.",
                    headers={"Retry-After": str(retry)},
                )
            q.append(now)

    def reset(self) -> None:
        with self._lock:
            self._events.clear()


rate_limiter = RateLimiter()
