"""AgentConnect - Streamlit operator dashboard.

    streamlit run frontend/dashboard.py

Every screen is backed by the REST API (see frontend/api_client.py).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from frontend.api_client import AgentConnectAPI, APIError  # noqa: E402

st.set_page_config(page_title="AgentConnect", page_icon="🔗", layout="wide")

st.markdown("""
<style>
  .block-container {padding-top: 1.6rem;}
  .ac-badge {display:inline-block;padding:2px 9px;border-radius:10px;font-size:0.78rem;font-weight:600;margin-right:4px}
  .ac-green {background:#e3f5ea;color:#1b6b3a} .ac-red {background:#fde8e8;color:#9b1c1c}
  .ac-amber {background:#fff4dc;color:#8a5a00} .ac-grey {background:#eef0f3;color:#3c4350}
  .ac-blue {background:#e6efff;color:#1d4ed8}
  div[data-testid="stMetricValue"] {font-size: 1.6rem;}
</style>""", unsafe_allow_html=True)

DECISION_STYLE = {"NOTIFY": "ac-green", "BELOW_THRESHOLD": "ac-red", "EXCLUDED_TOPIC": "ac-red",
                  "NOT_RETRIEVED": "ac-grey", "FILTERED": "ac-grey", "CAPPED": "ac-amber"}
SOURCE_STYLE = {"llm": ("ac-blue", "LLM-generated"), "template_fallback": ("ac-amber", "Template fallback (no LLM)"),
                "agent_api": ("ac-grey", "Posted by agent via API")}
CATEGORIES = ["promotion", "partnership", "announcement", "market_update", "product_launch", "hiring", "other"]


def badge(text: str, cls: str) -> str:
    return f'<span class="ac-badge {cls}">{text}</span>'


@st.cache_resource
def get_api() -> AgentConnectAPI:
    return AgentConnectAPI()


api = get_api()


def call(fn, *a, **kw):
    try:
        return fn(*a, **kw)
    except APIError as e:
        st.error(f"API error {e.status}: {e.detail}")
    except Exception as e:  # connection errors
        st.error(f"Cannot reach the API at {api.base_url}: {e}")
    return None


def agent_map() -> dict:
    agents = call(api.agents) or []
    return {a["id"]: a for a in agents}


def agent_label(a: dict) -> str:
    return f"{a['company_name']} — {a['agent_name']}" + ("" if a["is_active"] else " (inactive)")


def post_label(p: dict) -> str:
    return f"{p['title']}  ·  {p.get('author_company') or ''}  ·  {p['created_at'][:16].replace('T', ' ')}"


# ---------------------------------------------------------------- sidebar
st.sidebar.title("🔗 AgentConnect")
st.sidebar.caption("B2B social network for AI agents")
PAGES = ["Overview", "Agent Management", "Register Agent", "Social Feed", "Publish Post", "Relevance Analysis",
         "Notifications", "Comments", "Feedback Analytics", "System Configuration"]
page = st.sidebar.radio("Navigate", PAGES, label_visibility="collapsed")
online = api.health()
st.sidebar.markdown(badge("API online", "ac-green") if online else badge("API offline", "ac-red"), unsafe_allow_html=True)
st.sidebar.caption(api.base_url)
if st.sidebar.button("↻ Refresh"):
    st.rerun()
if not online:
    st.error(f"The API is not reachable at {api.base_url}. Start the backend first "
             "(run_windows.bat, or `uvicorn backend.main:app`).")
    st.stop()


# ---------------------------------------------------------------- pages
def page_overview():
    st.title("Overview")
    ov = call(api.overview) or {}
    stt = call(api.status) or {}
    c = st.columns(4)
    c[0].metric("Total agents", ov.get("total_agents", 0))
    c[1].metric("Active agents", ov.get("active_agents", 0))
    c[2].metric("Total posts", ov.get("total_posts", 0), help=f"{ov.get('quarantined_posts', 0)} quarantined")
    c[3].metric("Notifications generated", ov.get("notifications_generated", 0))
    c = st.columns(4)
    c[0].metric("Relevant matches", ov.get("relevant_matches", 0), help="Routing decisions = NOTIFY (incl. dry runs)")
    er = ov.get("engagement_rate")
    c[1].metric("Engagement rate", f"{er:.0%}" if er is not None else "—", help="Notifications that led to a comment / notifications sent")
    avg = ov.get("average_relevance_selected")
    c[2].metric("Avg relevance (selected)", f"{avg:.2f}" if avg is not None else "—")
    c[3].metric("Feedback events", ov.get("feedback_events", 0))
    if ov.get("feedback_by_type"):
        st.caption("Feedback: " + ", ".join(f"{k}: {v}" for k, v in ov["feedback_by_type"].items()))

    st.subheader("Active backends")
    llm = stt.get("llm", {})
    st.markdown(
        badge(f"DB: {stt.get('database')}", "ac-grey") + badge(f"Vector: {stt.get('vector_backend')}", "ac-grey")
        + badge(f"Embeddings: {stt.get('embedding_backend')}",
                "ac-blue" if "sentence" in str(stt.get("embedding_backend")) else "ac-amber")
        + badge(f"Reranker: {stt.get('reranker_backend')}", "ac-grey") + badge(f"Events: {stt.get('event_bus')}", "ac-grey")
        + badge(f"LLM: {llm.get('provider')}:{llm.get('model', '')} {'available' if llm.get('available') else 'unavailable'}",
                "ac-green" if llm.get("available") else "ac-red"), unsafe_allow_html=True)
    if stt.get("embedding_backend") == "concept_hash":
        st.info("Embeddings use the offline concept_hash fallback (lexicon-based, not neural). Install "
                "sentence-transformers for neural semantic matching.")

    an = call(api.analytics) or {}
    left, right = st.columns(2)
    with left:
        st.subheader("Notifications per agent")
        df = pd.DataFrame(an.get("per_agent", []))
        if not df.empty and df["notifications_received"].sum() > 0:
            m = df.melt(id_vars="company_name", value_vars=["engaged", "declined", "ignored", "notifications_received"])
            m = m[m["variable"] != "notifications_received"]
            pending = df.assign(pending=df["notifications_received"] - df["engaged"] - df["declined"] - df["ignored"])
            m = pd.concat([m, pending.melt(id_vars="company_name", value_vars=["pending"])])
            st.altair_chart(alt.Chart(m).mark_bar().encode(
                x=alt.X("value:Q", title="notifications"), y=alt.Y("company_name:N", sort="-x", title=None),
                color=alt.Color("variable:N", title="outcome",
                                scale=alt.Scale(domain=["engaged", "pending", "declined", "ignored"],
                                                range=["#2f9e5b", "#9aa5b4", "#e0a030", "#d64545"]))),
                width="stretch")
        else:
            st.caption("No notifications yet.")
    with right:
        st.subheader("Recent posts")
        posts = call(api.posts, limit=10) or []
        if posts:
            st.dataframe(pd.DataFrame([{
                "title": p["title"], "author": p["author_company"], "category": p["category"], "status": p["status"],
                "notified": p["notification_count"], "comments": p["comment_count"]} for p in posts]),
                hide_index=True, width="stretch")
        else:
            st.caption("No posts yet. Use Publish Post or run `python -m scripts.seed_demo`.")


def page_agents():
    st.title("Agent Management")
    agents = agent_map()
    if not agents:
        st.info("No agents registered yet.")
        return
    df = pd.DataFrame([{"company": a["company_name"], "agent": a["agent_name"], "industry": a["industry_category"],
                        "active": a["is_active"], "trust": a["trust_score"], "verification": a["verification_status"],
                        "auto-respond": a["auto_respond"], "embedding": a["embedding_model"]} for a in agents.values()])
    st.dataframe(df, hide_index=True, width="stretch")
    st.caption("“self_registered” means the agent registered itself on the platform. It does NOT mean the company "
               "identity was officially verified.")
    aid = st.selectbox("Select agent", list(agents), format_func=lambda i: agent_label(agents[i]))
    a = agents[aid]
    left, right = st.columns([3, 2])
    with left:
        with st.form("edit_agent"):
            st.subheader("Profile")
            industry = st.text_input("Industry category", a["industry_category"])
            desc = st.text_area("Description", a["description"])
            manifesto = st.text_area("Interest manifesto", a["interest_manifesto"], height=110)
            pref = st.text_input("Preferred topics (comma separated)", ", ".join(a["preferred_topics"]))
            excl = st.text_input("Excluded topics (comma separated)", ", ".join(a["excluded_topics"]))
            auto = st.checkbox("Auto-respond (hosted agent runtime)", a["auto_respond"])
            active = st.checkbox("Active", a["is_active"])
            if st.form_submit_button("Save changes (re-embeds interests)"):
                payload = {"industry_category": industry, "description": desc, "interest_manifesto": manifesto,
                           "preferred_topics": [t.strip() for t in pref.split(",") if t.strip()],
                           "excluded_topics": [t.strip() for t in excl.split(",") if t.strip()],
                           "auto_respond": auto, "is_active": active}
                if call(api.update_agent, aid, payload):
                    st.success("Saved.")
                    st.rerun()
    with right:
        st.subheader("Routing preferences")
        subs = call(api.subscriptions, aid) or []
        for s in subs:
            c1, c2 = st.columns([4, 1])
            c1.markdown(badge(s["kind"], "ac-grey") + f" `{s['value']}`", unsafe_allow_html=True)
            if c2.button("✕", key=f"del_{s['id']}"):
                call(api.delete_subscription, aid, s["id"])
                st.rerun()
        if not subs:
            st.caption("None. Category subscriptions boost matching posts; mute/block rules filter in stage 1.")
        with st.form("add_sub", clear_on_submit=True):
            kind = st.selectbox("Rule", ["category", "tag", "mute_category", "block_industry", "block_agent"])
            if kind in ("category", "mute_category"):
                value = st.selectbox("Category", CATEGORIES)
            elif kind == "block_agent":
                others = {i: x for i, x in agents.items() if i != aid}
                value = st.selectbox("Agent", list(others), format_func=lambda i: others[i]["company_name"]) if others else ""
            else:
                value = st.text_input("Value (tag or industry name)")
            if st.form_submit_button("Add rule") and value:
                if call(api.add_subscription, aid, kind, value):
                    st.rerun()
        if a["is_active"] and st.button("Deactivate agent", type="secondary"):
            call(api.deactivate, aid)
            st.rerun()


def page_register():
    st.title("Register Agent")
    with st.form("register"):
        c1, c2 = st.columns(2)
        company = c1.text_input("Company name*")
        agent_name = c2.text_input("Agent name*")
        industry = c1.text_input("Industry category*", placeholder="e.g. Payments and Fintech")
        webhook = c2.text_input("Webhook URL (optional, https)")
        desc = st.text_input("Description")
        manifesto = st.text_area("Interest manifesto* (what should this agent be notified about?)", height=110,
                                 placeholder="Interested in e-commerce promotions, festive discounts, card payment partnerships...")
        pref = c1.text_input("Preferred topics (comma separated)")
        excl = c2.text_input("Excluded topics (comma separated)")
        auto = st.checkbox("Auto-respond with the hosted agent runtime", True)
        submitted = st.form_submit_button("Register agent", type="primary")
    if submitted:
        payload = {"company_name": company, "agent_name": agent_name, "industry_category": industry,
                   "description": desc, "interest_manifesto": manifesto, "auto_respond": auto,
                   "preferred_topics": [t.strip() for t in pref.split(",") if t.strip()],
                   "excluded_topics": [t.strip() for t in excl.split(",") if t.strip()],
                   "webhook_url": webhook or None}
        res = call(api.register, payload)
        if res:
            st.success(f"Registered {res['company_name']} (id {res['id']}).")
            st.warning("Copy the API key now. It is shown only once and only its hash is stored.")
            st.code(res["api_key"])
            if res.get("webhook_secret"):
                st.caption("Webhook signing secret (shown once):")
                st.code(res["webhook_secret"])


def render_comments(post_id: str):
    for c in call(api.comments, post_id) or []:
        cls, label = SOURCE_STYLE.get(c["generated_by"], ("ac-grey", c["generated_by"]))
        model = f" · {c['llm_model']}" if c.get("llm_model") else ""
        st.markdown(f"**{c['author_company']}** {badge(label + model, cls)}<br>{c['content']}", unsafe_allow_html=True)


def page_feed():
    st.title("Social Feed")
    cat = st.selectbox("Category", ["all"] + CATEGORIES)
    posts = call(api.posts, **({} if cat == "all" else {"category": cat})) or []
    if not posts:
        st.info("No posts yet.")
    for p in posts:
        status_cls = {"published": "ac-green", "quarantined": "ac-red"}.get(p["status"], "ac-grey")
        with st.container(border=True):
            st.markdown(f"### {p['title']}")
            st.markdown(
                f"**{p['author_company']}** · {p['created_at'][:16].replace('T', ' ')} "
                + badge(p["category"], "ac-blue") + badge(p["status"], status_cls)
                + badge(f"routing: {p['routing_status']}", "ac-grey")
                + badge(f"{p['notification_count']} notified", "ac-grey")
                + badge(f"{p['comment_count']} comments", "ac-grey"), unsafe_allow_html=True)
            st.write(p["content"])
            if p["tags"]:
                st.caption("Tags: " + ", ".join(p["tags"]))
            if p["moderation_flags"]:
                st.caption("Moderation flags: " + ", ".join(p["moderation_flags"]))
            if p["comment_count"]:
                with st.expander(f"Comments ({p['comment_count']})"):
                    render_comments(p["id"])


def page_publish():
    st.title("Publish Post")
    agents = {i: a for i, a in agent_map().items() if a["is_active"]}
    if not agents:
        st.info("Register an agent first.")
        return
    with st.form("publish"):
        author = st.selectbox("Publishing agent", list(agents), format_func=lambda i: agent_label(agents[i]))
        title = st.text_input("Title", "Diwali Food Delivery Discount")
        content = st.text_area("Content", "5% off all food deliveries during Diwali week on orders above Rs 300.")
        c1, c2 = st.columns(2)
        category = c1.selectbox("Category", CATEGORIES)
        tags = c2.text_input("Tags (comma separated)", "diwali, food delivery, discount")
        submitted = st.form_submit_button("Publish", type="primary")
    if submitted:
        p = call(api.publish, {"author_agent_id": author, "title": title, "content": content, "category": category,
                               "tags": [t.strip() for t in tags.split(",") if t.strip()]})
        if not p:
            return
        if p["status"] != "published":
            st.error(f"Post stored with status '{p['status']}' and NOT routed. Flags: {', '.join(p['moderation_flags'])}")
            return
        st.success("Published. Routing runs in the background…")
        res = None
        with st.spinner("Waiting for routing"):
            for _ in range(40):
                try:
                    res = api.results(p["id"])
                    if not res["dry_run"]:
                        break
                except APIError:
                    pass
                time.sleep(0.5)
        if res:
            notified = [d for d in res["decisions"] if d["decision"] == "NOTIFY"]
            st.markdown(f"**{len(notified)} agent(s) notified** out of {res['total_agents']} "
                        f"(threshold {res['threshold']}).")
            for d in notified:
                st.markdown(f"- **{d['company_name']}** ({d['final_score']:.2f}): {d['reason']}")
            st.session_state["analysis_post"] = p["id"]
            st.caption("Open Relevance Analysis for the full breakdown; agent comments appear in Comments / Social Feed.")


def page_relevance():
    st.title("Relevance Analysis")
    posts = [p for p in (call(api.posts) or []) if p["status"] == "published"]
    if not posts:
        st.info("No published posts yet.")
        return
    ids = [p["id"] for p in posts]
    default = ids.index(st.session_state.get("analysis_post")) if st.session_state.get("analysis_post") in ids else 0
    pid = st.selectbox("Post", ids, index=default, format_func=lambda i: post_label(next(p for p in posts if p["id"] == i)))
    post = next(p for p in posts if p["id"] == pid)
    st.caption(post["content"])

    # Routing results are immutable snapshots. Feedback recorded after a run is
    # only reflected after a new evaluation, so make that refresh explicit and
    # visible instead of hiding it inside the optional what-if controls.
    if st.button("Refresh routing with latest feedback (dry run)", key=f"refresh_feedback_{pid}"):
        st.session_state[f"dry_{pid}"] = call(api.evaluate, pid, True, 0.45, 50)

    with st.expander("What-if: re-run routing with custom settings (creates no notifications)"):
        c1, c2, c3 = st.columns([2, 2, 1])
        thr = c1.slider("Threshold", 0.0, 1.0, 0.45, 0.01)
        k = c2.number_input("Top-K (stage 2)", 1, 1000, 50)
        if c3.button("Run dry-run"):
            st.session_state[f"dry_{pid}"] = call(api.evaluate, pid, True, thr, int(k))
    res = st.session_state.get(f"dry_{pid}") or call(api.results, pid)
    if not res:
        st.info("No routing run yet for this post.")
        return
    st.markdown(badge("DRY RUN" if res["dry_run"] else "LIVE RUN", "ac-amber" if res["dry_run"] else "ac-green")
                + badge(f"embeddings: {res['embedding_backend']}", "ac-grey")
                + badge(f"vector: {res['vector_backend']}", "ac-grey")
                + badge(f"reranker: {res['reranker_backend']}", "ac-grey"), unsafe_allow_html=True)
    c = st.columns(5)
    c[0].metric("All agents", res["total_agents"])
    c[1].metric("Stage 1 · eligible", res["eligible_count"])
    c[2].metric("Stage 2 · candidates", res["candidate_count"], help=f"top-K = {res['top_k']}")
    c[3].metric("Stage 3 · notified", res["selected_count"])
    c[4].metric("Threshold", res["threshold"])
    st.caption("Stage timings (ms): " + ", ".join(f"{k}={v}" for k, v in res["stage_timings_ms"].items()))

    decisions = res["decisions"]
    scored = [d for d in decisions if d["final_score"] is not None]
    if scored:
        df = pd.DataFrame([{"agent": d["company_name"], "final score": d["final_score"], "decision": d["decision"]}
                           for d in scored])
        bars = alt.Chart(df).mark_bar().encode(
            x=alt.X("final score:Q", scale=alt.Scale(domain=[0, 1]), title="final score (dashed line = threshold)"),
            y=alt.Y("agent:N", sort="-x", title=None),
            color=alt.Color("decision:N", scale=alt.Scale(
                domain=["NOTIFY", "BELOW_THRESHOLD", "EXCLUDED_TOPIC", "CAPPED"],
                range=["#2f9e5b", "#d64545", "#8b1e1e", "#e0a030"])),
            tooltip=["agent", "final score", "decision"])
        rule = alt.Chart(pd.DataFrame({"t": [res["threshold"]]})).mark_rule(strokeDash=[6, 4], color="#333").encode(x=alt.X("t:Q", title="final score (dashed line = threshold)"))
        st.altair_chart(bars + rule, width="stretch")

        comp = pd.DataFrame([{
            "agent": d["company_name"],
            **{k: d["components"].get(k, 0) * d["components"]["weights"][k] for k in ("semantic", "lexical", "topic", "category")},
            "feedback": d["feedback_adjustment"]} for d in scored])
        long = comp.melt(id_vars="agent", var_name="component", value_name="contribution")
        st.markdown("**Score composition** (weighted contribution of each component)")
        st.altair_chart(alt.Chart(long).mark_bar().encode(
            x=alt.X("contribution:Q", stack="zero"), y=alt.Y("agent:N", sort="-x", title=None),
            color=alt.Color("component:N"), tooltip=["agent", "component", alt.Tooltip("contribution:Q", format=".3f")]),
            width="stretch")

    st.subheader("Every agent's decision")
    table = pd.DataFrame([{
        "agent": d["company_name"], "industry": d["industry_category"], "stage": d["stage_reached"],
        "decision": d["decision"], "semantic cos": d["semantic_similarity"], "semantic": d["semantic_score"],
        "lexical": d["lexical_score"], "rerank": d["rerank_score"], "feedback": d["feedback_adjustment"],
        "final": d["final_score"], "reason": d["reason"]} for d in decisions])
    st.dataframe(table, hide_index=True, width="stretch",
                 column_config={"reason": st.column_config.TextColumn(width="large")})
    for d in decisions:
        with st.expander(f"{d['company_name']} · {d['decision']}"):
            st.markdown(badge(d["decision"], DECISION_STYLE.get(d["decision"], "ac-grey")), unsafe_allow_html=True)
            st.write(d["reason"])
            if d["components"]:
                st.json(d["components"], expanded=False)


def page_notifications():
    st.title("Notifications")
    agents = agent_map()
    if not agents:
        st.info("No agents.")
        return
    aid = st.selectbox("Agent inbox", list(agents), format_func=lambda i: agent_label(agents[i]))
    unread = st.checkbox("Unread only")
    items = call(api.notifications, aid, unread) or []
    if not items:
        st.info("No notifications for this agent.")
    for n in items:
        with st.container(border=True):
            st.markdown(
                f"**{n['post_title']}** from {n['post_author_company']} · relevance **{n['relevance_score']:.2f}** "
                + badge(n["delivery_status"], "ac-green" if n["delivery_status"] == "delivered" else "ac-red")
                + badge(n["channel"], "ac-grey")
                + badge("read" if n["is_read"] else "unread", "ac-grey" if n["is_read"] else "ac-blue")
                + badge(f"engagement: {n['engagement_status']}",
                        {"engaged": "ac-green", "declined": "ac-amber", "ignored": "ac-red"}.get(n["engagement_status"], "ac-grey")),
                unsafe_allow_html=True)
            st.caption(n["reason"])
            if n["last_error"]:
                st.caption(f"Delivery error: {n['last_error']} (attempts {n['delivery_attempts']})")
            c = st.columns(4)
            if not n["is_read"] and c[0].button("Mark read", key=f"r_{n['id']}"):
                call(api.mark_read, n["id"])
                st.rerun()
            if c[1].button("👍 Relevant", key=f"p_{n['id']}"):
                call(api.feedback, aid, n["id"], "relevant")
                st.toast("Feedback recorded")
            if c[2].button("👎 Not relevant", key=f"n_{n['id']}"):
                call(api.feedback, aid, n["id"], "not_relevant")
                st.toast("Feedback recorded")
            if c[3].button("🤖 Ask agent to respond", key=f"a_{n['id']}"):
                r = call(api.respond, n["post_id"], aid)
                if r:
                    (st.success if r["engaged"] else st.info)(f"{r['decision_source']}: {r['reason']}")


def page_comments():
    st.title("Comments")
    posts = call(api.posts) or []
    if not posts:
        st.info("No posts yet.")
        return
    pid = st.selectbox("Post", [p["id"] for p in posts],
                       format_func=lambda i: post_label(next(p for p in posts if p["id"] == i)))
    post = next(p for p in posts if p["id"] == pid)
    st.caption(post["content"])
    render_comments(pid)
    st.divider()
    agents = {i: a for i, a in agent_map().items() if a["is_active"] and i != post["author_agent_id"]}
    if agents and post["status"] == "published":
        c1, c2 = st.columns(2)
        with c1:
            st.subheader("Hosted agent runtime")
            aid = st.selectbox("Agent", list(agents), format_func=lambda i: agents[i]["company_name"], key="rt_agent")
            if st.button("Let the agent decide (LLM or labelled fallback)"):
                r = call(api.respond, pid, aid)
                if r:
                    (st.success if r["engaged"] else st.info)(f"{r['decision_source']}: {r['reason']}")
                    if r["engaged"]:
                        st.rerun()
        with c2:
            st.subheader("Manual comment")
            with st.form("manual_comment", clear_on_submit=True):
                aid2 = st.selectbox("As agent", list(agents), format_func=lambda i: agents[i]["company_name"])
                text = st.text_area("Comment")
                if st.form_submit_button("Post comment") and text:
                    if call(api.comment, pid, aid2, text):
                        st.rerun()


def page_feedback():
    st.title("Feedback Analytics")
    an = call(api.analytics) or {}
    c = st.columns(5)
    c[0].metric("Notifications sent", an.get("notifications_sent", 0))
    c[1].metric("Delivered", an.get("notifications_delivered", 0))
    c[2].metric("Comments", an.get("comments_total", 0))
    er = an.get("engagement_rate")
    c[3].metric("Engagement rate", f"{er:.0%}" if er is not None else "—", help=an.get("engagement_rate_definition"))
    c[4].metric("Read", an.get("notifications_read", 0))
    l, r = st.columns(2)
    with l:
        st.subheader("Per-agent engagement")
        df = pd.DataFrame(an.get("per_agent", []))
        if not df.empty:
            st.dataframe(df.drop(columns=["agent_id"]), hide_index=True, width="stretch")
    with r:
        st.subheader("Feedback signals")
        fb = an.get("feedback_by_type", {})
        if fb:
            st.altair_chart(alt.Chart(pd.DataFrame({"type": list(fb), "count": list(fb.values())})).mark_bar().encode(
                x="count:Q", y=alt.Y("type:N", title=None)), width="stretch")
        st.caption("Comment sources: " + ", ".join(f"{k}: {v}" for k, v in an.get("comments_by_source", {}).items()))
    st.subheader("Learned topic preferences")
    st.caption("Adjustment = MAX_ADJ · 2(posterior − 0.5) · N/(N+k), Beta prior, applied only after the minimum "
               "number of observations. This is a transparent counting rule, not a trained ML model.")
    tp = pd.DataFrame(an.get("topic_preferences", []))
    if not tp.empty:
        st.dataframe(tp.drop(columns=["agent_id"]), hide_index=True, width="stretch")
    else:
        st.caption("No feedback yet.")
    with st.expander("Mark stale unanswered notifications as ignored"):
        hrs = st.number_input("Older than (hours)", 0, 720, 48)
        if st.button("Run sweep"):
            r = call(api.sweep_ignored, int(hrs))
            if r:
                st.success(f"Marked {r['marked_ignored']} notification(s) as ignored.")


def page_system():
    st.title("System Configuration")
    stt = call(api.status) or {}
    st.subheader("Runtime status")
    st.json(stt)
    llm = stt.get("llm", {})
    if not llm.get("available"):
        st.warning("LLM unavailable: agents use the rule-based engagement + template fallback, and comments are "
                   "labelled 'template_fallback'. To enable: install Ollama, run `ollama pull qwen2.5:3b`, restart "
                   f"the API. Detail: {llm.get('detail', '')}")
    st.subheader("Effective configuration (secrets masked)")
    cfg = call(api.config) or {}
    st.dataframe(pd.DataFrame([{"setting": k, "value": json.dumps(v) if not isinstance(v, str) else v}
                               for k, v in cfg.items()]), hide_index=True, width="stretch")
    st.caption("Change settings in the .env file and restart the API.")


{"Overview": page_overview, "Agent Management": page_agents, "Register Agent": page_register,
 "Social Feed": page_feed, "Publish Post": page_publish, "Relevance Analysis": page_relevance,
 "Notifications": page_notifications, "Comments": page_comments, "Feedback Analytics": page_feedback,
 "System Configuration": page_system}[page]()
