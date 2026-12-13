import json
import time

import httpx
import pytest
from sqlalchemy.exc import IntegrityError

from tests.conftest import ADMIN, publish
from tests.test_relevance import DIWALI


@pytest.fixture()
def no_auto(monkeypatch, client):
    from backend.config import get_settings
    monkeypatch.setattr(get_settings(), "auto_respond", False)


def test_notifications_created_for_selected_agents_only(client, demo_agents, no_auto):
    p = publish(client, demo_agents["Swiggy"], **DIWALI)
    res = client.get(f"/api/v1/relevance/results/{p['id']}").json()
    selected = {d["agent_id"] for d in res["decisions"] if d["decision"] == "NOTIFY"}
    assert selected
    for company, a in demo_agents.items():
        inbox = client.get(f"/api/v1/notifications/{a['id']}", headers={"X-API-Key": a["api_key"]}).json()
        got = [n for n in inbox if n["post_id"] == p["id"]]
        assert bool(got) == (a["id"] in selected), company
        for n in got:
            assert n["delivery_status"] == "delivered" and n["channel"] == "in_app"
            assert n["post_author_company"] == "Swiggy" and n["reason"].startswith("Selected")
            assert n["relevance_score"] >= res["threshold"]


def test_duplicate_notifications_prevented(client, demo_agents, db, no_auto):
    p = publish(client, demo_agents["Swiggy"], **DIWALI)
    count = client.get(f"/api/v1/posts/{p['id']}").json()["notification_count"]
    # re-run live routing twice and re-deliver the event: no extra notifications
    for _ in range(2):
        r = client.post(f"/api/v1/relevance/evaluate/{p['id']}", headers=ADMIN, json={"dry_run": False})
        assert r.status_code == 200
    from backend.events import get_event_bus
    get_event_bus().publish("post.published", {"post_id": p["id"]})
    assert client.get(f"/api/v1/posts/{p['id']}").json()["notification_count"] == count
    # the database constraint itself also blocks duplicates
    from backend.models import Notification
    existing = db.query(Notification).filter(Notification.post_id == p["id"]).first()
    db.add(Notification(post_id=p["id"], agent_id=existing.agent_id, relevance_score=0.9))
    with pytest.raises(IntegrityError):
        db.commit()
    db.rollback()


def test_mark_read_and_ownership(client, demo_agents, no_auto):
    p = publish(client, demo_agents["Swiggy"], **DIWALI)
    pp = demo_agents["PhonePe"]
    key = {"X-API-Key": pp["api_key"]}
    n = client.get(f"/api/v1/notifications/{pp['id']}", headers=key).json()[0]
    assert n["is_read"] is False
    other = {"X-API-Key": demo_agents["Bajaj Auto"]["api_key"]}
    assert client.put(f"/api/v1/notifications/{n['id']}/read", headers=other).status_code == 403
    assert client.get(f"/api/v1/notifications/{pp['id']}", headers=other).status_code == 403
    r = client.put(f"/api/v1/notifications/{n['id']}/read", headers=key).json()
    assert r["is_read"] is True and r["read_at"]
    assert client.get(f"/api/v1/notifications/{pp['id']}?unread_only=true", headers=key).json() == []


# ------------------------------------------------------------------ webhooks
def test_hmac_signature_roundtrip_and_replay_protection():
    from backend.services.webhook_service import sign_payload, verify_signature
    body = b'{"x":1}'
    ts = int(time.time())
    sig = sign_payload("whsec_abc", ts, body)
    assert verify_signature("whsec_abc", body, ts, sig)
    assert not verify_signature("whsec_wrong", body, ts, sig)
    assert not verify_signature("whsec_abc", b'{"x":2}', ts, sig)          # tampered body
    assert not verify_signature("whsec_abc", body, ts - 3600, sign_payload("whsec_abc", ts - 3600, body))  # stale


def _settings(monkeypatch, **kw):
    from backend.config import get_settings
    for k, v in kw.items():
        monkeypatch.setattr(get_settings(), k, v)


def test_webhook_delivery_signed_with_retry(monkeypatch, client):
    from backend.services import webhook_service
    _settings(monkeypatch, webhook_allow_private_hosts=True, webhook_backoff_base_seconds=0.0)
    calls = []

    def handler(request: httpx.Request):
        calls.append(request)
        return httpx.Response(500 if len(calls) < 3 else 200)

    c = httpx.Client(transport=httpx.MockTransport(handler))
    res = webhook_service.deliver("https://agent.example.com/hook", "whsec_s", {"event": "t", "a": 1},
                                  client=c, sleep=lambda s: None)
    assert res.success and res.attempts == 3
    req = calls[-1]
    assert webhook_service.verify_signature("whsec_s", req.content, req.headers["X-AgentConnect-Timestamp"],
                                            req.headers["X-AgentConnect-Signature"])
    assert json.loads(req.content) == {"event": "t", "a": 1}


def test_webhook_client_error_not_retried_and_breaker_opens(monkeypatch, client):
    from backend.services import webhook_service
    _settings(monkeypatch, webhook_allow_private_hosts=True, webhook_backoff_base_seconds=0.0,
              webhook_circuit_failure_threshold=2)
    webhook_service.reset_breaker()
    calls = []
    c = httpx.Client(transport=httpx.MockTransport(lambda r: calls.append(r) or httpx.Response(404)))
    res = webhook_service.deliver("https://bad.example.com/h", "s", {}, client=c, sleep=lambda s: None)
    assert not res.success and res.attempts == 1 and len(calls) == 1
    webhook_service.deliver("https://bad.example.com/h", "s", {}, client=c, sleep=lambda s: None)
    res = webhook_service.deliver("https://bad.example.com/h", "s", {}, client=c, sleep=lambda s: None)
    assert res.attempts == 0 and "circuit open" in res.error and len(calls) == 2


def test_webhook_ssrf_and_scheme_guard(monkeypatch, client):
    from backend.services.webhook_service import WebhookURLRejected, validate_webhook_url
    with pytest.raises(WebhookURLRejected):
        validate_webhook_url("http://example.com/hook")         # http not allowed by default
    with pytest.raises(WebhookURLRejected):
        validate_webhook_url("https://127.0.0.1/hook")         # loopback
    with pytest.raises(WebhookURLRejected):
        validate_webhook_url("https://10.0.0.5/hook")          # private
    with pytest.raises(WebhookURLRejected):
        validate_webhook_url("ftp://example.com/x")


def test_notification_delivered_by_webhook_when_enabled(monkeypatch, client, demo_agents, no_auto):
    from backend.services import webhook_service
    received = []
    real_deliver = webhook_service.deliver

    def fake_deliver(url, secret, payload, **kw):
        c = httpx.Client(transport=httpx.MockTransport(lambda r: received.append(r) or httpx.Response(200)))
        return real_deliver(url, secret, payload, client=c, sleep=lambda s: None)

    _settings(monkeypatch, webhook_delivery_enabled=True, webhook_allow_private_hosts=True)
    monkeypatch.setattr(webhook_service, "deliver", fake_deliver)
    pp = demo_agents["PhonePe"]
    client.put(f"/api/v1/agents/{pp['id']}", headers=ADMIN, json={"webhook_url": "https://hooks.phonepe.example/ac"})
    publish(client, demo_agents["Swiggy"], **DIWALI)
    inbox = client.get(f"/api/v1/notifications/{pp['id']}", headers=ADMIN).json()
    assert inbox[0]["channel"] == "webhook" and inbox[0]["delivery_status"] == "delivered"
    from backend.security import derive_webhook_secret
    req = received[0]
    assert webhook_service.verify_signature(derive_webhook_secret(pp["id"]), req.content,
                                            req.headers["X-AgentConnect-Timestamp"],
                                            req.headers["X-AgentConnect-Signature"])
    body = json.loads(req.content)
    assert body["post"]["title"] == DIWALI["title"] and "untrusted" in body["security_note"]
    assert derive_webhook_secret(pp["id"]) not in req.content.decode()  # secret never sent
