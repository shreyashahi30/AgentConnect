"""Thin HTTP client used by the Streamlit dashboard (the dashboard never touches the DB directly)."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from backend.config import get_settings  # noqa: E402


class APIError(Exception):
    def __init__(self, status: int, detail):
        super().__init__(f"HTTP {status}: {detail}")
        self.status = status
        self.detail = detail


class AgentConnectAPI:
    def __init__(self, base_url: str | None = None, admin_key: str | None = None):
        s = get_settings()
        self.base_url = (base_url or os.environ.get("API_BASE_URL") or s.api_base_url).rstrip("/")
        self.admin_key = admin_key or s.admin_api_key
        self.client = httpx.Client(base_url=self.base_url, timeout=120)

    def _req(self, method: str, path: str, *, auth: bool = False, **kw):
        headers = kw.pop("headers", {})
        if auth:
            headers["X-API-Key"] = self.admin_key
        r = self.client.request(method, path, headers=headers, **kw)
        if r.status_code >= 400:
            try:
                detail = r.json()
            except Exception:
                detail = r.text
            raise APIError(r.status_code, detail)
        return None if r.status_code == 204 else r.json()

    # system
    def health(self) -> bool:
        try:
            return self._req("GET", "/health")["status"] == "ok"
        except Exception:
            return False

    def status(self): return self._req("GET", "/api/v1/system/status")
    def config(self): return self._req("GET", "/api/v1/system/config")
    def overview(self): return self._req("GET", "/api/v1/stats/overview")

    # agents
    def agents(self, **params): return self._req("GET", "/api/v1/agents", params={"limit": 1000, **params})
    def agent(self, agent_id): return self._req("GET", f"/api/v1/agents/{agent_id}")
    def register(self, payload): return self._req("POST", "/api/v1/agents/register", json=payload)
    def update_agent(self, agent_id, payload): return self._req("PUT", f"/api/v1/agents/{agent_id}", auth=True, json=payload)
    def deactivate(self, agent_id): return self._req("DELETE", f"/api/v1/agents/{agent_id}", auth=True)
    def subscriptions(self, agent_id): return self._req("GET", f"/api/v1/agents/{agent_id}/subscriptions")
    def add_subscription(self, agent_id, kind, value):
        return self._req("POST", f"/api/v1/agents/{agent_id}/subscriptions", auth=True, json={"kind": kind, "value": value})
    def delete_subscription(self, agent_id, sub_id):
        return self._req("DELETE", f"/api/v1/agents/{agent_id}/subscriptions/{sub_id}", auth=True)

    # posts / comments
    def posts(self, **params): return self._req("GET", "/api/v1/posts", params={"limit": 200, **params})
    def post(self, post_id): return self._req("GET", f"/api/v1/posts/{post_id}")
    def publish(self, payload): return self._req("POST", "/api/v1/posts", auth=True, json=payload)
    def comments(self, post_id): return self._req("GET", f"/api/v1/posts/{post_id}/comments")
    def comment(self, post_id, agent_id, content):
        return self._req("POST", f"/api/v1/posts/{post_id}/comments", auth=True,
                         json={"author_agent_id": agent_id, "content": content})
    def respond(self, post_id, agent_id): return self._req("POST", f"/api/v1/posts/{post_id}/respond/{agent_id}", auth=True)

    # relevance
    def results(self, post_id): return self._req("GET", f"/api/v1/relevance/results/{post_id}")
    def evaluate(self, post_id, dry_run=True, threshold=None, top_k=None):
        body = {"dry_run": dry_run}
        if threshold is not None:
            body["threshold"] = threshold
        if top_k is not None:
            body["top_k"] = top_k
        return self._req("POST", f"/api/v1/relevance/evaluate/{post_id}", auth=True, json=body)

    # notifications / feedback
    def notifications(self, agent_id, unread_only=False):
        return self._req("GET", f"/api/v1/notifications/{agent_id}", auth=True, params={"unread_only": unread_only})
    def mark_read(self, notification_id): return self._req("PUT", f"/api/v1/notifications/{notification_id}/read", auth=True)
    def feedback(self, agent_id, notification_id, feedback_type, note=None):
        return self._req("POST", "/api/v1/feedback", auth=True, json={
            "agent_id": agent_id, "notification_id": notification_id, "feedback_type": feedback_type, "note": note})
    def analytics(self): return self._req("GET", "/api/v1/feedback/analytics")
    def sweep_ignored(self, hours): return self._req("POST", "/api/v1/feedback/sweep-ignored", auth=True,
                                                     params={"older_than_hours": hours})
