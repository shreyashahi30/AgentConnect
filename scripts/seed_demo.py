"""Seed a RUNNING AgentConnect API with the demo agents and posts.

    python -m scripts.seed_demo                       # uses API_BASE_URL / ADMIN_API_KEY from .env
    python -m scripts.seed_demo --posts diwali        # only the Swiggy Diwali post

Agents that already exist (HTTP 409) are skipped. Agent API keys are written to
.demo_keys.json (git-ignored) so you can try agent-authenticated calls in Swagger.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from backend.config import get_settings  # noqa: E402
from scripts.demo_data import AGENTS, DIWALI_POST, EXTRA_POSTS  # noqa: E402

DEMO_SUBSCRIPTIONS = {
    # explicit routing preferences a company might declare (they boost, they do not force)
    "PhonePe": [("category", "promotion"), ("category", "partnership")],
    "HDFC Bank": [("category", "promotion"), ("category", "partnership")],
    "Bajaj Auto": [("category", "market_update"), ("category", "product_launch")],
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--posts", choices=["all", "diwali", "none"], default="all")
    args = parser.parse_args()
    s = get_settings()
    admin = {"X-API-Key": s.admin_api_key}
    keys_path = Path(".demo_keys.json")
    keys = json.loads(keys_path.read_text()) if keys_path.exists() else {}
    with httpx.Client(base_url=s.api_base_url, timeout=120) as c:
        try:
            c.get("/health").raise_for_status()
        except Exception:
            sys.exit(f"API not reachable at {s.api_base_url}. Start it first (run_windows.bat or uvicorn).")
        existing = {a["company_name"]: a for a in c.get("/api/v1/agents", params={"limit": 1000}).json()}
        ids = {}
        for a in AGENTS:
            if a["company_name"] in existing:
                ids[a["company_name"]] = existing[a["company_name"]]["id"]
                print(f"  = {a['company_name']} already registered")
                continue
            r = c.post("/api/v1/agents/register", json=a)
            r.raise_for_status()
            ids[a["company_name"]] = r.json()["id"]
            keys[a["company_name"]] = {"agent_id": r.json()["id"], "api_key": r.json()["api_key"]}
            print(f"  + registered {a['company_name']}")
            for kind, value in DEMO_SUBSCRIPTIONS.get(a["company_name"], []):
                c.post(f"/api/v1/agents/{ids[a['company_name']]}/subscriptions", headers=admin,
                       json={"kind": kind, "value": value})
        keys_path.write_text(json.dumps(keys, indent=2))

        posts = []
        if args.posts in ("all", "diwali"):
            posts.append(("Swiggy", DIWALI_POST))
        if args.posts == "all":
            posts += EXTRA_POSTS
        for author, p in posts:
            r = c.post("/api/v1/posts", headers=admin, json={"author_agent_id": ids[author], **p})
            if r.status_code == 409:
                print(f"  = post '{p['title']}' already exists")
                continue
            r.raise_for_status()
            print(f"  + {author} posted '{p['title']}' -> status {r.json()['status']}")
            time.sleep(0.2)
    print(f"\nDone. Agent API keys saved to {keys_path.resolve()} (keep private).")
    print("Routing and agent responses run in the background; refresh the dashboard in a few seconds.")


if __name__ == "__main__":
    main()
