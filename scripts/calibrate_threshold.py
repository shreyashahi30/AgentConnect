"""Calibrate the relevance threshold against labelled judgements.

    python -m scripts.calibrate_threshold

Builds a throw-away SQLite database with the demo agents and posts, runs routing
in dry-run mode with threshold 0, and reports for the ACTIVE embedding backend:
  * raw cosine distribution for relevant vs not-relevant pairs (to set cos_floor/cos_ceil)
  * precision / recall / F1 for a sweep of thresholds (ambiguous pairs excluded)
Run it again after switching embedding backend (e.g. once sentence-transformers is installed).
"""
from __future__ import annotations

import os
import statistics
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def main() -> None:
    tmp = tempfile.mkdtemp()
    os.environ["DATABASE_URL"] = f"sqlite:///{Path(tmp) / 'calibration.db'}"
    os.environ.setdefault("EVENT_BUS", "inline")
    os.environ["LLM_PROVIDER"] = "disabled"

    from backend.config import get_settings
    get_settings.cache_clear()
    from backend.database import SessionLocal, init_db
    from backend.models import Agent
    from backend.schemas import AgentRegister, PostCreate
    from backend.services import agent_service, post_service, relevance_engine
    from backend.services.embedding_service import get_embedding_service
    from scripts.calibration_labels import LABELS
    from scripts.demo_data import AGENTS, DIWALI_POST, EXTRA_POSTS

    init_db()
    db = SessionLocal()
    ids = {}
    for a in AGENTS:
        agent, _, _ = agent_service.register_agent(db, AgentRegister(**a))
        ids[a["company_name"]] = agent.id
    names = {v: k for k, v in ids.items()}
    posts = [("Swiggy", DIWALI_POST)] + EXTRA_POSTS
    rows = []  # (label, final, raw_cos)
    for author, p in posts:
        post = post_service.create_post(db, PostCreate(author_agent_id=ids[author], **p))
        out = relevance_engine.route_post(db, post, dry_run=True, threshold=0.0)
        lab = LABELS[p["title"]]
        for log in out.logs:
            company = names[log.target_agent_id]
            if company == author:
                continue
            if company in lab["ambiguous"]:
                label = None
            else:
                label = company in lab["relevant"]
            final = log.final_score if log.final_score is not None else 0.0
            rows.append((label, final, log.vector_score, p["title"], company))

    emb = get_embedding_service()
    print(f"Embedding backend: {emb.name}  (cos_floor={emb.backend.cos_floor}, cos_ceil={emb.backend.cos_ceil})")
    rel_cos = [r[2] for r in rows if r[0] is True and r[2] is not None]
    non_cos = [r[2] for r in rows if r[0] is False and r[2] is not None]
    if rel_cos and non_cos:
        q = lambda xs, p: sorted(xs)[min(len(xs) - 1, int(p * len(xs)))]
        print(f"Raw cosine  relevant: mean={statistics.mean(rel_cos):.3f} p10={q(rel_cos,.1):.3f} p90={q(rel_cos,.9):.3f}")
        print(f"Raw cosine  not-rel : mean={statistics.mean(non_cos):.3f} p10={q(non_cos,.1):.3f} p90={q(non_cos,.9):.3f}")

    labelled = [r for r in rows if r[0] is not None]
    print(f"\nLabelled pairs: {len(labelled)} ({sum(r[0] for r in labelled)} relevant), "
          f"ambiguous excluded: {sum(r[0] is None for r in rows)}")
    print(f"{'thresh':>6} {'prec':>6} {'recall':>6} {'f1':>6} {'TP':>3} {'FP':>3} {'FN':>3}")
    best = (0, 0)
    for t in [x / 100 for x in range(20, 81, 5)]:
        tp = sum(1 for r in labelled if r[0] and r[1] >= t)
        fp = sum(1 for r in labelled if not r[0] and r[1] >= t)
        fn = sum(1 for r in labelled if r[0] and r[1] < t)
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        if f1 > best[0] + 1e-9:
            best = (f1, t)
        print(f"{t:6.2f} {prec:6.2f} {rec:6.2f} {f1:6.2f} {tp:3d} {fp:3d} {fn:3d}")
    print(f"\nBest F1 {best[0]:.2f} at threshold {best[1]:.2f}  (current RELEVANCE_THRESHOLD={get_settings().relevance_threshold})")
    if "-v" in sys.argv:
        print("\nPer-pair scores:")
        for label, final, cos, title, company in sorted(rows, key=lambda r: (r[3], -r[1])):
            tag = {True: "REL", False: "---", None: "amb"}[label]
            print(f"  {tag} {final:5.3f} cos={cos if cos is None else round(cos,3)}  {title[:38]:38} {company}")
    db.close()


if __name__ == "__main__":
    main()
