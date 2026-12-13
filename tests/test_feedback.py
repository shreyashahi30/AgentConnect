"""Feedback collection and the bounded, explainable routing adjustment."""
import pytest

from tests.conftest import ADMIN, publish
from tests.test_relevance import DIWALI, by_company, evaluate


@pytest.fixture()
def no_auto(monkeypatch, client):
    from backend.config import get_settings
    monkeypatch.setattr(get_settings(), "auto_respond", False)


def test_feedback_recorded_with_topics(client, demo_agents, no_auto):
    p = publish(client, demo_agents["Swiggy"], **DIWALI)
    hd = demo_agents["HDFC Bank"]
    r = client.post("/api/v1/feedback", headers={"X-API-Key": hd["api_key"]},
                    json={"agent_id": hd["id"], "post_id": p["id"], "feedback_type": "not_relevant", "note": "x"})
    assert r.status_code == 201
    fb = r.json()
    assert fb["notification_id"] and fb["source"] == "explicit"
    assert "category:promotion" in fb["topics"] and "tag:diwali" in fb["topics"]
    assert any(t.startswith("concept:") for t in fb["topics"])
    # cannot submit feedback for someone else
    other = client.post("/api/v1/feedback", headers={"X-API-Key": hd["api_key"]},
                        json={"agent_id": demo_agents["PhonePe"]["id"], "post_id": p["id"], "feedback_type": "relevant"})
    assert other.status_code == 403
    bad = client.post("/api/v1/feedback", headers=ADMIN, json={"agent_id": hd["id"], "feedback_type": "relevant"})
    assert bad.status_code == 422


def test_adjustment_math_is_bounded_and_needs_evidence(client, monkeypatch):
    from backend.config import get_settings
    from backend.services.feedback_service import _topic_adjustment
    s = get_settings()
    assert _topic_adjustment(0, s.feedback_min_observations - 1) == 0.0        # too little evidence
    small = _topic_adjustment(0, 3)
    large = _topic_adjustment(0, 30)
    assert -s.feedback_max_adjustment <= large < small < 0                     # grows with evidence
    assert abs(large) <= s.feedback_max_adjustment
    assert _topic_adjustment(30, 0) > 0
    assert abs(_topic_adjustment(5, 5)) < 1e-9                                  # balanced -> no change


def test_negative_feedback_lowers_future_scores(client, demo_agents, no_auto):
    sw, hd = demo_agents["Swiggy"], demo_agents["HDFC Bank"]
    base = publish(client, sw, **DIWALI)
    score0 = by_company(evaluate(client, base["id"]))["HDFC Bank"]
    assert score0["feedback_adjustment"] == 0.0
    # HDFC repeatedly says food-delivery festive promos are not relevant
    for i, festival in enumerate(["Holi", "Onam", "Pongal", "Eid", "Navratri"]):
        p = publish(client, sw, title=f"{festival} food delivery discount",
                    content=f"Flat {i + 3}% off food delivery orders during {festival}.",
                    category="promotion", tags=["food delivery", "discount"])
        client.post("/api/v1/feedback", headers={"X-API-Key": hd["api_key"]},
                    json={"agent_id": hd["id"], "post_id": p["id"], "feedback_type": "not_relevant"})
    after = by_company(evaluate(client, base["id"]))["HDFC Bank"]
    assert after["feedback_adjustment"] < 0
    assert after["final_score"] < score0["final_score"]
    assert abs((score0["final_score"] + after["feedback_adjustment"]) - after["final_score"]) < 1e-3
    assert "Feedback adjustment" in after["reason"]
    details = after["components"]["feedback"]["topics"]
    assert any(d["topic"] == "category:promotion" and d["negative"] >= 5 for d in details)
    # other agents unaffected
    assert by_company(evaluate(client, base["id"]))["PhonePe"]["feedback_adjustment"] == 0.0


def test_engagement_strengthens_preference(client, demo_agents, mock_llm):
    sw, pa = demo_agents["Swiggy"], demo_agents["Paytm"]
    base = publish(client, sw, **DIWALI)
    s0 = by_company(evaluate(client, base["id"]))["Paytm"]["final_score"]
    for fest in ["Holi", "Onam", "Pongal", "Eid"]:
        p = publish(client, sw, title=f"{fest} festive cashback on food", content=f"Merchant cashback on food orders for {fest}.",
                    category="promotion", tags=["festive", "cashback"])
        client.post("/api/v1/feedback", headers={"X-API-Key": pa["api_key"]},
                    json={"agent_id": pa["id"], "post_id": p["id"], "feedback_type": "relevant"})
    s1 = by_company(evaluate(client, base["id"]))["Paytm"]
    assert s1["feedback_adjustment"] > 0 and s1["final_score"] > s0


def test_implicit_ignore_sweep_and_analytics(client, demo_agents, no_auto, db):
    p = publish(client, demo_agents["Swiggy"], **DIWALI)
    notified = client.get(f"/api/v1/posts/{p['id']}").json()["notification_count"]
    assert notified >= 2
    pp = demo_agents["PhonePe"]
    client.post(f"/api/v1/posts/{p['id']}/comments", headers={"X-API-Key": pp["api_key"]},
                json={"author_agent_id": pp["id"], "content": "PhonePe could add UPI cashback on these Diwali orders."})
    r = client.post("/api/v1/feedback/sweep-ignored?older_than_hours=0", headers=ADMIN)
    assert r.json()["marked_ignored"] == notified - 1
    a = client.get("/api/v1/feedback/analytics").json()
    assert a["notifications_sent"] == notified
    assert a["engagement_breakdown"]["engaged"] == 1
    assert a["engagement_rate"] == round(1 / notified, 4)
    assert a["feedback_by_source"]["implicit_comment"] == 1
    assert a["feedback_by_source"]["implicit_timeout"] == notified - 1
    assert client.post("/api/v1/feedback/sweep-ignored", headers={"X-API-Key": pp["api_key"]}).status_code == 403
