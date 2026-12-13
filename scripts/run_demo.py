"""Self-contained console demo of the whole pipeline (no server needed).

    python -m scripts.run_demo

Uses a temporary SQLite database. Uses Ollama if it is running (LLM_PROVIDER=ollama),
otherwise the clearly-labelled template fallback.
"""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def main() -> None:
    os.environ["DATABASE_URL"] = f"sqlite:///{Path(tempfile.mkdtemp()) / 'demo.db'}"
    os.environ["EVENT_BUS"] = "inline"
    os.environ.setdefault("LOG_LEVEL", "WARNING")
    from fastapi.testclient import TestClient

    from backend.config import get_settings
    get_settings.cache_clear()
    from backend.main import app
    from scripts.demo_data import AGENTS, DIWALI_POST

    s = get_settings()
    admin = {"X-API-Key": s.admin_api_key}
    with TestClient(app) as c:
        st = c.get("/api/v1/system/status").json()
        print(f"Embedding: {st['embedding_backend']} | Vector search: {st['vector_backend']} | "
              f"LLM: {st['llm']['provider']} available={st['llm']['available']}")
        ids = {}
        for a in AGENTS:
            ids[a["company_name"]] = c.post("/api/v1/agents/register", json=a).json()["id"]
        print(f"Registered {len(ids)} agents.\n")
        post = c.post("/api/v1/posts", headers=admin, json={"author_agent_id": ids["Swiggy"], **DIWALI_POST}).json()
        print(f"Swiggy posted: \"{post['content']}\"\n")
        res = c.get(f"/api/v1/relevance/results/{post['id']}").json()
        print(f"Stage 1: {res['total_agents']} agents -> {res['eligible_count']} eligible | "
              f"Stage 2: {res['candidate_count']} candidates | Stage 3: {res['selected_count']} notified "
              f"(threshold {res['threshold']})  timings(ms)={res['stage_timings_ms']}\n")
        print(f"{'Agent':15} {'Decision':16} {'Final':>6} {'Sem':>5} {'Lex':>5} {'Topic':>5} {'Cat':>5}")
        for d in res["decisions"]:
            comp = d["components"]
            f = lambda v: f"{v:5.2f}" if isinstance(v, (int, float)) else "    -"
            print(f"{d['company_name']:15} {d['decision']:16} {f(d['final_score']):>6} {f(comp.get('semantic'))} "
                  f"{f(comp.get('lexical'))} {f(comp.get('topic'))} {f(comp.get('category'))}")
            print(f"{'':15} -> {d['reason'][:150]}")
        print("\nComments:")
        for cm in c.get(f"/api/v1/posts/{post['id']}/comments").json():
            print(f"  [{cm['generated_by']}{' ' + cm['llm_model'] if cm['llm_model'] else ''}] "
                  f"{cm['author_company']}: {cm['content']}")
        print("\nEngagement rate:", c.get("/api/v1/feedback/analytics").json()["engagement_rate"])


if __name__ == "__main__":
    main()
