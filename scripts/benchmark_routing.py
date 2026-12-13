"""Measure routing latency with N synthetic agents (real measurement, local machine).

    python -m scripts.benchmark_routing --agents 2000 --posts 20

Uses a temporary SQLite DB and the ACTIVE embedding backend. Agent embeddings are
computed in batches (as in production bulk onboarding). Reports per-stage timings.
"""
from __future__ import annotations

import argparse
import os
import random
import statistics
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

INDUSTRIES = {
    "Payments and Fintech": "UPI cashback, merchant payments, wallet offers, card payment partnerships",
    "Banking and Financial Services": "credit card offers, consumer loans, co-branded promotions, festive cashback",
    "Automobile Manufacturing": "two-wheeler demand, dealer networks, vehicle financing, EV batteries",
    "Food Delivery": "restaurant partnerships, delivery fleets, payment offers on food orders",
    "Online Travel": "flight bookings, hotel partnerships, holiday travel demand",
    "E-commerce Marketplace": "sale events, seller partnerships, logistics, bank offers",
    "Telecom": "mobile data plans, recharge offers, 5G network coverage",
    "Insurance": "health insurance, motor insurance claims, premium discounts",
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--agents", type=int, default=2000)
    ap.add_argument("--posts", type=int, default=20)
    args = ap.parse_args()
    os.environ["DATABASE_URL"] = f"sqlite:///{Path(tempfile.mkdtemp()) / 'bench.db'}"
    os.environ["EVENT_BUS"] = "inline"
    os.environ["LLM_PROVIDER"] = "disabled"
    from backend.config import get_settings
    get_settings.cache_clear()
    from backend.database import SessionLocal, init_db
    from backend.models import Agent, Post
    from backend.security import hash_api_key
    from backend.services import relevance_engine
    from backend.services.agent_service import _embed_agents
    from backend.services.embedding_service import get_embedding_service, post_text

    init_db()
    db = SessionLocal()
    rng = random.Random(42)
    t0 = time.perf_counter()
    batch = []
    for i in range(args.agents):
        ind = rng.choice(list(INDUSTRIES))
        a = Agent(company_name=f"Company {i}", company_key=f"company {i}", industry_category=ind,
                  agent_name=f"Agent {i}", description=ind,
                  interest_manifesto=f"Interested in {INDUSTRIES[ind]} and regional growth in zone {i % 37}.",
                  preferred_topics=[t.strip() for t in INDUSTRIES[ind].split(",")[:2]], excluded_topics=[],
                  api_key_hash=hash_api_key(f"k{i}"))
        batch.append(a)
        if len(batch) == 500:
            _embed_agents(batch)
            db.add_all(batch)
            db.commit()
            batch = []
    if batch:
        _embed_agents(batch)
        db.add_all(batch)
        db.commit()
    onboarding = time.perf_counter() - t0
    emb = get_embedding_service()
    print(f"Backend: {emb.name}. Onboarded {args.agents} agents (batch embedding) in {onboarding:.1f}s")

    author = db.query(Agent).first()
    texts = ["Diwali 5% off on food delivery orders", "New EV scooter dealer financing scheme",
             "Holiday flight bookings up 30%", "Co-branded credit card with cashback on groceries",
             "5G recharge offer for students"]
    totals, stages = [], {"stage1_sql_filter": [], "stage2_hybrid_retrieval": [], "stage3_rerank": []}
    for i in range(args.posts):
        t = texts[i % len(texts)]
        p = Post(author_agent_id=author.id, title=t, content=f"{t} (benchmark post {i})", category="promotion",
                 tags=[], content_hash=f"h{i}")
        p.post_embedding = emb.embed(post_text(p)).tolist()
        p.embedding_model = emb.name
        db.add(p)
        db.commit()
        start = time.perf_counter()
        out = relevance_engine.route_post(db, p, dry_run=True)
        totals.append((time.perf_counter() - start) * 1000)
        for k in stages:
            stages[k].append(out.run.stage_timings_ms[k])
    print(f"Routed {args.posts} posts against {args.agents} agents (top_k={get_settings().routing_top_k}):")
    print(f"  total per post incl. decision logging: median {statistics.median(totals):.0f} ms, "
          f"max {max(totals):.0f} ms")
    for k, v in stages.items():
        print(f"  {k:25} median {statistics.median(v):.1f} ms")
    print("Note: these are single-process SQLite numbers on this machine, not a production benchmark.")
    db.close()


if __name__ == "__main__":
    main()
