"""Relevance engine: each stage in isolation plus explainability and configurability."""
import numpy as np

from tests.conftest import ADMIN, publish, register

DIWALI = dict(title="Diwali Food Delivery Discount",
              content="Swiggy is offering 5% off all food deliveries during Diwali week on orders above Rs 300.",
              category="promotion", tags=["diwali", "food delivery", "discount"])


def evaluate(client, post_id, **body):
    r = client.post(f"/api/v1/relevance/evaluate/{post_id}", headers=ADMIN, json={"dry_run": True, **body})
    assert r.status_code == 200, r.text
    return r.json()


def by_company(result):
    return {d["company_name"]: d for d in result["decisions"]}


def test_stage1_sql_filter_excludes_author_inactive_and_blocks(client, demo_agents):
    sw = demo_agents["Swiggy"]
    client.delete(f"/api/v1/agents/{demo_agents['Nykaa']['id']}", headers=ADMIN)
    pp, mm, zo = demo_agents["Paytm"], demo_agents["MakeMyTrip"], demo_agents["Zomato"]
    client.post(f"/api/v1/agents/{pp['id']}/subscriptions", headers=ADMIN,
                json={"kind": "block_industry", "value": "Food Delivery and Quick Commerce"})
    client.post(f"/api/v1/agents/{mm['id']}/subscriptions", headers=ADMIN,
                json={"kind": "mute_category", "value": "promotion"})
    client.post(f"/api/v1/agents/{zo['id']}/subscriptions", headers=ADMIN,
                json={"kind": "block_agent", "value": sw["id"]})
    res = evaluate(client, publish(client, sw, **DIWALI)["id"])
    d = by_company(res)
    assert res["total_agents"] == 12 and res["eligible_count"] == 7
    for name, needle in [("Swiggy", "own post"), ("Nykaa", "deactivated"), ("Paytm", "industry"),
                         ("MakeMyTrip", "muted"), ("Zomato", "blocks posts from Swiggy")]:
        assert d[name]["decision"] == "FILTERED" and d[name]["stage_reached"] == 1
        assert needle in d[name]["reason"], (name, d[name]["reason"])
        assert d[name]["notified"] is False


def test_stage2_dense_retrieval_ranks_by_cosine(client, demo_agents, db):
    from backend.models import Agent
    from backend.services.embedding_service import get_embedding_service
    from backend.services.vector_index import NumpyVectorIndex
    agents = db.query(Agent).all()
    q = get_embedding_service().embed("UPI cashback and merchant payment offers on festive food orders")
    hits = NumpyVectorIndex().search(db, q, agents, k=3)
    assert len(hits) == 3
    names = {a.id: a.company_name for a in agents}
    ranked = [names[i] for i in sorted(hits, key=hits.get, reverse=True)]
    assert ranked[0] in {"PhonePe", "Paytm"}
    assert "Bajaj Auto" not in ranked
    # scores are true cosines of the stored vectors
    for aid, s in hits.items():
        v = np.asarray(next(a for a in agents if a.id == aid).interest_embedding)
        assert abs(float(v @ q) - s) < 1e-5


def test_top_k_limits_candidates_and_logs_not_retrieved(client, demo_agents):
    res = evaluate(client, publish(client, demo_agents["Swiggy"], **DIWALI)["id"], top_k=3)
    assert res["candidate_count"] == 3
    assert sum(d["decision"] == "NOT_RETRIEVED" for d in res["decisions"]) == 11 - 3
    assert all(d["stage_reached"] == 2 for d in res["decisions"] if d["decision"] == "NOT_RETRIEVED")


def test_lexical_retrieval_rescues_exact_rare_terms(client):
    author = register(client, company_name="Author", industry_category="Logistics",
                      interest_manifesto="Interested in warehouse automation and logistics robotics.")
    rare = register(client, company_name="Niche", industry_category="Industrial",
                    interest_manifesto="Interested in zeolite catalysts and zeolite supply contracts for refineries.")
    for i in range(5):
        register(client, company_name=f"Filler{i}", industry_category="Fintech",
                 interest_manifesto=f"Interested in UPI payment cashback offers and merchant promotions {i}.")
    p = publish(client, author, title="Zeolite supply tender", content="We are tendering zeolite supply for 2027.",
                category="announcement")
    res = evaluate(client, p["id"], top_k=1)
    d = by_company(res)
    assert d["Niche"]["stage_reached"] == 3  # retrieved
    assert d["Niche"]["lexical_score"] > 0


def test_stage3_components_scores_and_explanations(client, demo_agents):
    res = evaluate(client, publish(client, demo_agents["Swiggy"], **DIWALI)["id"])
    pp = by_company(res)["PhonePe"]
    for key in ("semantic_similarity", "semantic_score", "lexical_score", "rerank_score", "final_score"):
        assert pp[key] is not None
    c = pp["components"]
    assert set(c["weights"]) == {"semantic", "lexical", "topic", "category"}
    expected = sum(c["weights"][k] * c[k] for k in ("semantic", "lexical", "topic", "category"))
    assert abs(expected - pp["rerank_score"]) < 1e-3
    assert pp["decision"] == "NOTIFY" and pp["reason"].startswith("Selected")
    assert "food delivery discounts" in c["matched_topics"]
    bajaj = by_company(res)["Bajaj Auto"]
    assert bajaj["decision"] != "NOTIFY" and bajaj["reason"]


def test_threshold_is_configurable(client, demo_agents):
    pid = publish(client, demo_agents["Swiggy"], **DIWALI)["id"]
    all_in = evaluate(client, pid, threshold=0.0)
    assert all_in["selected_count"] == all_in["candidate_count"]
    none = evaluate(client, pid, threshold=1.0)
    assert none["selected_count"] == 0
    default = evaluate(client, pid)
    assert default["threshold"] == 0.45 and 0 < default["selected_count"] < all_in["selected_count"]


def test_excluded_topic_is_a_hard_rule(client):
    author = register(client, company_name="Author", industry_category="Food Delivery",
                      interest_manifesto="Interested in restaurant partnerships and payment offers.")
    register(client, company_name="Picky", industry_category="Payments",
             interest_manifesto="Interested in food delivery discounts, UPI cashback and festive promotions.",
             excluded_topics=["alcohol"])
    p = publish(client, author, title="Diwali alcohol delivery discount",
                content="10% off alcohol and food delivery during Diwali.", category="promotion",
                tags=["alcohol", "food delivery"])
    d = by_company(evaluate(client, p["id"], threshold=0.0))["Picky"]
    assert d["decision"] == "EXCLUDED_TOPIC" and "alcohol" in d["reason"]


def test_category_subscription_boosts_score(client, demo_agents):
    pid = publish(client, demo_agents["Swiggy"], **DIWALI)["id"]
    before = by_company(evaluate(client, pid))["Paytm"]
    client.post(f"/api/v1/agents/{demo_agents['Paytm']['id']}/subscriptions", headers=ADMIN,
                json={"kind": "category", "value": "promotion"})
    after = by_company(evaluate(client, pid))["Paytm"]
    assert after["components"]["category"] == 1.0
    assert after["final_score"] > before["final_score"]
    assert "subscribed to category 'promotion'" in after["reason"]


def test_scores_come_from_profiles_not_hardcoding(client, demo_agents):
    """Rewrite Bajaj's manifesto to be about payments: its score must rise."""
    pid = publish(client, demo_agents["Swiggy"], **DIWALI)["id"]
    before = by_company(evaluate(client, pid))["Bajaj Auto"]["final_score"]
    client.put(f"/api/v1/agents/{demo_agents['Bajaj Auto']['id']}", headers=ADMIN, json={
        "interest_manifesto": "Interested in food delivery festive discounts, UPI cashback and merchant offers.",
        "preferred_topics": ["food delivery discounts"]})
    after = by_company(evaluate(client, pid))["Bajaj Auto"]["final_score"]
    assert after > before + 0.3


def test_dry_run_creates_no_notifications_and_results_endpoint(client, demo_agents, monkeypatch):
    from backend.config import get_settings
    monkeypatch.setattr(get_settings(), "auto_respond", False)
    sw = demo_agents["Swiggy"]
    pid = publish(client, sw, **DIWALI)["id"]
    live = client.get(f"/api/v1/relevance/results/{pid}").json()
    assert live["dry_run"] is False
    n_before = client.get(f"/api/v1/posts/{pid}").json()["notification_count"]
    evaluate(client, pid, threshold=0.0)
    assert client.get(f"/api/v1/posts/{pid}").json()["notification_count"] == n_before
    # results endpoint prefers the live run over later dry runs
    assert client.get(f"/api/v1/relevance/results/{pid}").json()["run_id"] == live["run_id"]
    assert set(live["stage_timings_ms"]) == {"stage1_sql_filter", "stage2_hybrid_retrieval", "stage3_rerank"}


def test_max_recipients_cap(client, demo_agents, monkeypatch):
    from backend.config import get_settings
    monkeypatch.setattr(get_settings(), "max_recipients_per_post", 1)
    res = evaluate(client, publish(client, demo_agents["Swiggy"], **DIWALI)["id"], threshold=0.0)
    assert res["selected_count"] == 1
    assert any(d["decision"] == "CAPPED" for d in res["decisions"])
