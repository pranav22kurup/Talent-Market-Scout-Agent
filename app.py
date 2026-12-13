"""
Minimal Streamlit Web UI for the Talent Market Scout Agent.
Handles both Human-in-the-Loop pauses (clarify + search-plan approval)
on the same LangGraph thread and exports JSON + Markdown briefs.

Run locally:
    streamlit run app.py
"""

import json
import os
import re
import uuid
import streamlit as st
from dotenv import load_dotenv
from langgraph.types import Command

load_dotenv()

# Bridge Streamlit Community Cloud secrets into environment variables for agent/
try:
    for key in ("ADZUNA_APP_ID", "ADZUNA_APP_KEY", "GOOGLE_API_KEY", "GEMINI_MODEL", "GEMINI_FALLBACK_MODEL"):
        if key in st.secrets and not os.getenv(key):
            os.environ[key] = str(st.secrets[key])
except Exception:
    pass

from agent.graph import build_graph  # noqa: E402


st.set_page_config(page_title="Talent Market Scout Agent", page_icon="🧭", layout="centered")
st.title("🧭 Talent Market Scout Agent")
st.caption("LangGraph stateful hiring intelligence with Human-in-the-Loop pauses & parallel batch analysis.")


def _slugify(text: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", text.lower()).strip("_")
    return slug[:50] or "market_brief"


def _reset_run() -> None:
    st.session_state.graph = build_graph()
    st.session_state.thread_id = f"web-{uuid.uuid4().hex[:8]}"
    st.session_state.result = None
    st.session_state.error = None


# Persist compiled graph (with MemorySaver) across Streamlit reruns
if "graph" not in st.session_state:
    _reset_run()


# --- Step 1: Request Input ---
with st.form("request_form"):
    hiring_request = st.text_input(
        "Hiring Request",
        placeholder="e.g., Data Analyst, Bangalore  or  Engineer, Texas",
    )
    start_clicked = st.form_submit_button("Run Market Scout", type="primary")

if start_clicked:
    if not hiring_request.strip():
        st.warning("Please enter a hiring request first.")
    else:
        _reset_run()
        config = {
            "configurable": {"thread_id": st.session_state.thread_id},
            "max_concurrency": 2,
        }
        initial_state = {
            "raw_request": hiring_request.strip(),
            "role": None,
            "location": None,
            "country_code": "us",
            "optional_details": {},
            "is_clear": False,
            "clarifying_questions": [],
            "user_answers": None,
            "search_plan": {},
            "postings": [],
            "fetch_errors": [],
            "retry_count": 0,
            "batch_analyses": [],
            "analysis_metrics": {},
            "market_brief": {},
            "market_brief_markdown": "",
        }
        with st.spinner("Running intake and scoping request..."):
            try:
                st.session_state.result = st.session_state.graph.invoke(initial_state, config=config)
            except Exception as exc:
                st.session_state.error = str(exc)

if st.session_state.get("error"):
    st.error(f"Run failed: {st.session_state.error}")

result = st.session_state.get("result")

# --- Step 2: Handle Active Interrupt Pauses (Clarify OR Approve Plan) ---
if result and "__interrupt__" in result:
    payload = result["__interrupt__"][0].value
    pause_type = payload.get("type", "clarify")
    config = {
        "configurable": {"thread_id": st.session_state.thread_id},
        "max_concurrency": 2,
    }

    if pause_type == "clarify":
        st.info(f"**Pause 1 — Clarification Needed** *(thread: `{st.session_state.thread_id}`)*")
        st.write(payload.get("message", "Please clarify:"))
        for idx, q in enumerate(payload.get("questions", []), start=1):
            st.markdown(f"**{idx}.** {q}")

        with st.form("clarify_form"):
            answer = st.text_area(
                "Your answer",
                placeholder="e.g., Software Engineer, Austin, Mid-level, Hybrid",
            )
            resume_clarify = st.form_submit_button("Submit & Continue", type="primary")

        if resume_clarify:
            with st.spinner("Updating scope and drafting search plan..."):
                try:
                    st.session_state.result = st.session_state.graph.invoke(
                        Command(resume=answer.strip() or "No additional preferences"),
                        config=config,
                    )
                    st.rerun()
                except Exception as exc:
                    st.error(f"Resume failed: {exc}")

    elif pause_type == "approve_plan":
        plan = payload.get("search_plan", {})
        st.info(f"**Pause 2 — Approve or Edit Search Plan** *(thread: `{st.session_state.thread_id}`)*")
        st.caption(f"Rationale: {plan.get('rationale', '')}")

        with st.form("approve_plan_form"):
            variants_text = st.text_input(
                "Job Title Variants (comma-separated)",
                value=", ".join(plan.get("title_variants", [])),
            )
            col1, col2 = st.columns([3, 1])
            with col1:
                loc_text = st.text_input("Location", value=plan.get("location", ""))
            with col2:
                cc_text = st.text_input("Country Code", value=plan.get("country_code", "us"))

            approve_btn = st.form_submit_button("Approve & Fetch Postings", type="primary")

        if approve_btn:
            edited_variants = [v.strip() for v in variants_text.split(",") if v.strip()]
            decision = {
                "title_variants": edited_variants or plan.get("title_variants", []),
                "location": loc_text.strip(),
                "country_code": cc_text.strip().lower() or plan.get("country_code", "us"),
            }
            with st.spinner("Fetching postings from Adzuna and running parallel market analysis..."):
                try:
                    st.session_state.result = st.session_state.graph.invoke(
                        Command(resume=decision),
                        config=config,
                    )
                    st.rerun()
                except Exception as exc:
                    st.error(f"Fetch/analysis failed: {exc}")

# --- Step 3: Display Final Brief & Export Buttons ---
elif result and result.get("market_brief_markdown"):
    st.success(f"Brief complete *(thread: `{st.session_state.thread_id}`)*")

    c1, c2, c3 = st.columns(3)
    c1.metric("Postings Fetched", len(result.get("postings", [])))
    c2.metric("Parallel Batches", len(result.get("batch_analyses", [])))
    c3.metric("Search Retries", result.get("retry_count", 0))

    st.divider()
    st.markdown(result["market_brief_markdown"])

    brief_json_str = json.dumps(result.get("market_brief", {}), indent=2, ensure_ascii=False)
    slug = _slugify(f"{result.get('role', 'role')}_{result.get('location', 'loc')}")

    d1, d2 = st.columns(2)
    d1.download_button(
        "Download Markdown (.md)",
        data=result["market_brief_markdown"],
        file_name=f"{slug}_brief.md",
        mime="text/markdown",
    )
    d2.download_button(
        "Download JSON (.json)",
        data=brief_json_str,
        file_name=f"{slug}_brief.json",
        mime="application/json",
    )

    with st.expander("View Raw Validated JSON"):
        st.json(result.get("market_brief", {}))