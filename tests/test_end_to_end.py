"""The full assignment scenario through the public API.

Expected outcomes are NOT hardcoded anywhere in the application: they must emerge
from the registered profiles and the routing algorithm.
"""
from tests.conftest import ADMIN, publish, register

PROFILES = {
    "Swiggy": dict(industry_category="Food Delivery and Quick Commerce", agent_name="Swiggy Growth Agent",
                   interest_manifesto="Interested in payment partner offers, bank card discounts on food orders "
                                      "and restaurant partnerships.",
                   preferred_topics=["payment offers", "card discounts"]),
    "PhonePe": dict(industry_category="Payments and Fintech", agent_name="PhonePe Agent",
                    interest_manifesto="Interested in e-commerce promotions, food delivery festive discounts, "
                                       "card payment partnerships and merchant cashback opportunities.",
                    preferred_topics=["upi cashback", "merchant offers", "festive promotions"]),
    "HDFC Bank": dict(industry_category="Banking and Financial Services", agent_name="HDFC Bank Agent",
                      interest_manifesto="Interested in credit and debit card offers, co-branded merchant promotions "
                                         "and festive season cashback campaigns on food delivery and e-commerce.",
                      preferred_topics=["card offers", "festive cashback"]),
    "Flipkart": dict(industry_category="E-commerce Marketplace", agent_name="Flipkart Agent",
                     interest_manifesto="Interested in online shopping sale events, seller partnerships and "
                                        "consumer electronics launches.",
                     preferred_topics=["sale events", "electronics launches"]),
    "Bajaj Auto": dict(industry_category="Automobile Manufacturing", agent_name="Bajaj Auto Agent",
                       interest_manifesto="Interested in two-wheeler demand, vehicle financing schemes, electric "
                                          "vehicle batteries and dealer network expansion.",
                       preferred_topics=["two-wheeler demand", "dealer network"]),
}


def test_full_assignment_scenario(client, mock_llm):
    # 1-5: register agents
    agents = {name: register(client, company_name=name, **p) for name, p in PROFILES.items()}
    sw = agents["Swiggy"]

    # 6: Swiggy publishes the Diwali offer (7: routing runs via the post.published event)
    post = publish(client, sw, title="Diwali Food Delivery Discount",
                   content="Swiggy is offering 5% off all food deliveries during Diwali.",
                   category="promotion", tags=["diwali", "food delivery", "discount"])
    assert post["status"] == "published"
    result = client.get(f"/api/v1/relevance/results/{post['id']}").json()
    assert result["dry_run"] is False
    decisions = {d["company_name"]: d for d in result["decisions"]}

    # 8: PhonePe and HDFC Bank selected; 9: Bajaj Auto excluded (by score, not by a rule)
    assert decisions["PhonePe"]["decision"] == "NOTIFY"
    assert decisions["HDFC Bank"]["decision"] == "NOTIFY"
    assert decisions["Bajaj Auto"]["decision"] in {"BELOW_THRESHOLD", "NOT_RETRIEVED"}
    assert decisions["Bajaj Auto"]["final_score"] < result["threshold"]
    assert decisions["Swiggy"]["decision"] == "FILTERED"
    assert decisions["PhonePe"]["final_score"] > decisions["Bajaj Auto"]["final_score"]
    for d in result["decisions"]:
        assert d["reason"], d["company_name"]

    # 10: notifications exist for exactly the selected agents
    selected = {n for n, d in decisions.items() if d["decision"] == "NOTIFY"}
    for name, a in agents.items():
        inbox = client.get(f"/api/v1/notifications/{a['id']}", headers={"X-API-Key": a["api_key"]}).json()
        assert bool(inbox) == (name in selected), name

    # 11: notified agents generated contextual comments via the (mock) LLM
    comments = client.get(f"/api/v1/posts/{post['id']}/comments").json()
    by = {c["author_company"]: c for c in comments}
    assert {"PhonePe", "HDFC Bank"} <= set(by)
    assert "Bajaj Auto" not in by
    for name in ("PhonePe", "HDFC Bank"):
        assert by[name]["generated_by"] == "llm"
        assert name in by[name]["content"] and "Diwali" in by[name]["content"]

    # 12: feedback - comments counted as engagement; HDFC also flags future food promos as not relevant
    analytics = client.get("/api/v1/feedback/analytics").json()
    assert analytics["engagement_breakdown"].get("engaged", 0) >= 2
    hd = agents["HDFC Bank"]
    before = decisions["HDFC Bank"]["final_score"]
    for fest in ["Holi", "Onam", "Pongal", "Eid", "Navratri", "Lohri"]:
        p = publish(client, sw, title=f"{fest} food delivery discount",
                    content=f"Flat discount on food delivery orders during {fest}.",
                    category="promotion", tags=["food delivery", "discount"])
        client.post("/api/v1/feedback", headers={"X-API-Key": hd["api_key"]},
                    json={"agent_id": hd["id"], "post_id": p["id"], "feedback_type": "not_relevant"})

    # 13: feedback influences future routing of a similar post
    again = client.post(f"/api/v1/relevance/evaluate/{post['id']}", headers=ADMIN, json={"dry_run": True}).json()
    hd_after = next(d for d in again["decisions"] if d["company_name"] == "HDFC Bank")
    assert hd_after["feedback_adjustment"] < 0
    assert hd_after["final_score"] < before
    overview = client.get("/api/v1/stats/overview").json()
    assert overview["total_agents"] == 5 and overview["notifications_generated"] >= 2


def test_threaded_event_bus_processes_in_background(client, monkeypatch):
    from backend.events import ThreadedEventBus, set_event_bus
    bus = ThreadedEventBus()
    set_event_bus(bus)
    sw = register(client, company_name="Swiggy", **PROFILES["Swiggy"])
    register(client, company_name="PhonePe", **PROFILES["PhonePe"])
    post = publish(client, sw, title="Diwali Food Delivery Discount",
                   content="Swiggy is offering 5% off all food deliveries during Diwali.",
                   category="promotion", tags=["diwali", "food delivery"])
    assert post["routing_status"] in {"pending", "routing", "routed"}  # API returned before/while routing
    assert bus.drain(timeout=30)
    assert client.get(f"/api/v1/posts/{post['id']}").json()["routing_status"] == "routed"
    assert client.get(f"/api/v1/posts/{post['id']}/comments").json()
