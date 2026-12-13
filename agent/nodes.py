"""
LangGraph node implementations for the Day 1 Talent Market Scout skeleton.

Each node function receives the current `AgentState` and returns a partial dict
containing only the state keys that node is updating.
"""
import time
from functools import lru_cache
import json
import os
from typing import Any, Dict, List
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.types import interrupt
from agent.analysis import compute_market_metrics, render_brief_markdown
from agent.state import (
    AgentState,
    BatchExtractionResult,
    BatchInputState,
    IntakeResult,
    MarketBrief,
    SearchPlan,
)
from agent.tools import fetch_adzuna_jobs


import socket

# Prefer IPv4 on AF_UNSPEC to prevent ~168s Windows IPv6 connect-timeout loops
if not getattr(socket.getaddrinfo, "_ipv4_patched", False):
    _orig_getaddrinfo = socket.getaddrinfo

    def _ipv4_first_getaddrinfo(host, port, family=0, type=0, proto=0, flags=0):
        if family == socket.AF_UNSPEC:
            try:
                return _orig_getaddrinfo(host, port, socket.AF_INET, type, proto, flags)
            except socket.gaierror:
                pass
        return _orig_getaddrinfo(host, port, family, type, proto, flags)

    _ipv4_first_getaddrinfo._ipv4_patched = True
    socket.getaddrinfo = _ipv4_first_getaddrinfo

    
# Load GOOGLE_API_KEY and GEMINI_MODEL from .env
load_dotenv()


@lru_cache(maxsize=4)
def _build_llm(model_name: str, max_retries: int = 1) -> ChatGoogleGenerativeAI:
    """Cache client instances so HTTP connections are reused; cap thinking on Gemini 4."""
    kwargs: Dict[str, Any] = {
        "model": model_name,
        "timeout": 30,
        "max_retries": max_retries,
    }
    if model_name.startswith("gemini-4"):
        kwargs["thinking_level"] = "low"
    return ChatGoogleGenerativeAI(**kwargs)


def get_llm() -> ChatGoogleGenerativeAI:
    model_name = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
    return _build_llm(model_name, max_retries=1)


def get_fallback_model_name() -> str:
    primary = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
    default_fb = "gemini-4-hydrogen" if primary != "gemini-4-hydrogen" else "gemini-3.5-flash-lite"
    return os.getenv("GEMINI_FALLBACK_MODEL", default_fb)


def invoke_structured(schema, messages):
    """Single primary attempt (0 nested loops) -> lazy fallback model, with timing logs."""
    primary_model = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
    primary_chain = _build_llm(primary_model, max_retries=0).with_structured_output(schema)

    t0 = time.perf_counter()
    try:
        res = primary_chain.invoke(messages)
        if res is not None:
            print(f"  [Timer] {schema.__name__} ({primary_model}) -> {time.perf_counter() - t0:.1f}s", flush=True)
            return res
        raise ValueError(f"Primary model returned None for {schema.__name__}")
    except Exception as exc:
        elapsed = time.perf_counter() - t0
        print(f"  [Warn] {schema.__name__} failed on {primary_model} after {elapsed:.1f}s: {exc}", flush=True)

    fb_model = get_fallback_model_name()
    print(f"  [Fallback] Switching to {fb_model} for {schema.__name__}...", flush=True)
    t1 = time.perf_counter()
    fallback_chain = _build_llm(fb_model, max_retries=1).with_structured_output(schema)
    res = fallback_chain.invoke(messages)
    if res is None:
        raise ValueError(f"Fallback model returned None for {schema.__name__}")
    print(f"  [Timer] {schema.__name__} ({fb_model}) -> {time.perf_counter() - t1:.1f}s", flush=True)
    return res


# =============================================================================
# Node 1: Intake & Ambiguity Check
# =============================================================================

def intake_node(state: AgentState) -> Dict[str, Any]:
    print("[1/6] Running intake...", flush=True)
    """
    Parse the raw hiring request into structured fields and decide whether
    it is specific enough to search or requires human clarification.
    """
    structured_llm = get_llm().with_structured_output(IntakeResult)

    system_prompt = (
        "You are a Talent Market Scout assistant helping recruiters scope a hiring request.\n"
        "Extract the job role, location, two-letter Adzuna country_code "
        "(us, in, gb, ca, au, de, fr, nl, sg, nz, za, br), and any optional details "
        "(seniority, work_mode, currency, notes).\n\n"
        "Decide whether the request is clear enough to gather accurate job market data:\n"
        "- Set is_clear=True if BOTH the specific role discipline AND a specific city/metro "
        "(or explicit remote region) are clear (e.g., 'Data Analyst, Bangalore' -> clear).\n"
        "- Set is_clear=False if the role is too generic/ambiguous (e.g., 'Engineer', 'Manager') "
        "OR the location is missing or a large state/country without city/remote clarity (e.g., 'Texas').\n"
        "- When is_clear=False, write 1 to 3 short, practical clarifying questions."
    )

    result: IntakeResult = invoke_structured(IntakeResult, [
        SystemMessage(content=system_prompt),
        HumanMessage(content=f"Hiring request: {state['raw_request']}"),
    ])

    return {
        "role": result.role,
        "location": result.location,
        "country_code": result.country_code.lower().strip(),
        "optional_details": result.optional_details.model_dump(exclude_none=True),
        "is_clear": result.is_clear,
        "clarifying_questions": result.clarifying_questions[:3],
    }


# =============================================================================
# Node 2: Human-in-the-Loop Clarifying Pause
# =============================================================================

def clarify_node(state: AgentState) -> Dict[str, Any]:
    """
    Pause graph execution using LangGraph's `interrupt()` to ask the user
    clarifying questions, then merge their answers into state upon resume.
    """
    # CRITICAL LANGGRAPH RULE:
    # `interrupt()` MUST come before any LLM calls or API side effects in this node.
    # When resumed via `Command(resume=answer)`, LangGraph re-executes this node
    # from line 1 and `interrupt(...)` immediately returns `answer`.
    user_response = interrupt({
        "type": "clarify",
        "message": "I need a few quick details before searching the job market:",
        "questions": state["clarifying_questions"],
    })

    

    merge_prompt = (
        "Combine the original hiring request, the clarifying questions asked, and the user's answers "
        "into a clean, updated hiring specification.\n"
        "Even if the user's answer is short or somewhat vague, make reasonable best-effort assumptions "
        "and set is_clear=True so the search can move forward."
    )

    user_context = (
        f"Original request: {state['raw_request']}\n"
        f"Previously extracted role: {state.get('role')}\n"
        f"Previously extracted location: {state.get('location')}\n"
        f"Questions asked: {state['clarifying_questions']}\n"
        f"User answers: {user_response}"
    )

    updated: IntakeResult = invoke_structured(IntakeResult, [
        SystemMessage(content=merge_prompt),
        HumanMessage(content=user_context),
    ])

    merged_details = {
        **state.get("optional_details", {}),
        **updated.optional_details.model_dump(exclude_none=True),
    }

    return {
        "user_answers": str(user_response),
        "role": updated.role or state.get("role"),
        "location": updated.location or state.get("location"),
        "country_code": updated.country_code.lower().strip(),
        "optional_details": merged_details,
        "is_clear": True,
    }


# =============================================================================
# Node 3: Plan the Search
# =============================================================================

def plan_search_node(state: AgentState) -> Dict[str, Any]:
    print("[2/6] Planning search...", flush=True)
    """
    Turn the clarified hiring scope into a concrete Adzuna search plan
    with 1-2 realistic job title variants and a clean location string.
    """
    

    system_prompt = (
        "You are planning a job market search against the Adzuna Jobs API.\n"
        "Given the role, location, country code, and optional details, draft a focused search plan "
        "with 1 to 2 clean job title variants that match how employers actually title job ads.\n"
        "Keep title variants concise (2-4 words) so Adzuna returns strong results."
    )

    context = (
        f"Role: {state.get('role')}\n"
        f"Location: {state.get('location')}\n"
        f"Country code: {state.get('country_code')}\n"
        f"Optional details: {state.get('optional_details')}"
    )

    plan: SearchPlan = invoke_structured(SearchPlan, [
        SystemMessage(content=system_prompt),
        HumanMessage(content=context),
    ])

    return {"search_plan": plan.model_dump()}

# =============================================================================
# Node 3b (Bonus): Human-in-the-Loop Pause to Approve / Edit Search Plan
# =============================================================================

def approve_plan_node(state: AgentState) -> Dict[str, Any]:
    """Pause so the user can approve or edit the drafted search plan before fetching."""
    decision = interrupt({
        "type": "approve_plan",
        "message": "Review the search plan before fetching postings:",
        "search_plan": state["search_plan"],
    })

    current_plan = dict(state["search_plan"])

    # Structured edit dict (used by the Streamlit Web UI)
    if isinstance(decision, dict):
        if decision.get("title_variants"):
            current_plan["title_variants"] = decision["title_variants"]
        if "location" in decision:
            current_plan["location"] = decision["location"]
        if decision.get("country_code"):
            current_plan["country_code"] = decision["country_code"].lower().strip()
        return {"search_plan": current_plan}

    # CLI string: blank / 'approve' / 'y' keeps plan unchanged
    text = str(decision or "").strip()
    if text.lower() in {"", "y", "yes", "ok", "approve"}:
        return {"search_plan": current_plan}

    # Free-text edit instructions merged via LLM structured output
    updated: SearchPlan = invoke_structured(SearchPlan, [
        SystemMessage(
            content="Update the existing Adzuna search plan using the user's edit instructions. Keep unchanged fields."
        ),
        HumanMessage(
            content=f"Current search plan:\n{json.dumps(current_plan)}\n\nUser edits: {text}"
        ),
    ])
    return {"search_plan": updated.model_dump()}

# =============================================================================
# Node 4: Fetch Postings via LLM Tool Calling + Deduplication
# =============================================================================

def fetch_postings_node(state: AgentState) -> Dict[str, Any]:
    print("[3/6] Fetching postings from Adzuna...", flush=True)
    """
    Bind the `fetch_adzuna_jobs` tool to Gemini so the model decides how to call it,
    execute the requested tool calls, and deduplicate the returned postings.
    """
    plan = state["search_plan"]
    llm_with_tools = get_llm().bind_tools([fetch_adzuna_jobs])

    system_prompt = (
        "You are a jobs data fetcher. Use the `fetch_adzuna_jobs` tool to execute the search plan.\n"
        "Call `fetch_adzuna_jobs` once for each title variant in `title_variants` using the planned "
        "location, country_code, and results_per_page=30."
    )

    ai_message = llm_with_tools.invoke([
        SystemMessage(content=system_prompt),
        HumanMessage(content=f"Execute this search plan using your tool:\n{plan}"),
    ])

    raw_postings: List[Dict[str, Any]] = list(state.get("postings", []))
    errors: List[str] = list(state.get("fetch_errors", []))

    if not ai_message.tool_calls:
        errors.append("Model did not generate any tool calls during fetch_postings.")
    else:
        for tool_call in ai_message.tool_calls:
            if tool_call["name"] == "fetch_adzuna_jobs":
                tool_result = fetch_adzuna_jobs.invoke(tool_call["args"])
                if tool_result.get("error"):
                    errors.append(tool_result["error"])
                raw_postings.extend(tool_result.get("postings", []))

    # Deduplicate by BOTH Adzuna ID and (title, company, location) fingerprint to catch reposts
    seen_ids = set()
    seen_fingerprints = set()
    unique_postings: List[Dict[str, Any]] = []

    for job in raw_postings:
        job_id = job.get("id")
        fingerprint = (
            job.get("title", "").lower().strip(),
            job.get("company", "").lower().strip(),
            job.get("location", "").lower().strip(),
        )
        if (job_id and job_id in seen_ids) or fingerprint in seen_fingerprints:
            continue
        if job_id:
            seen_ids.add(job_id)
        seen_fingerprints.add(fingerprint)
        unique_postings.append(job)

    return {
        "postings": unique_postings,
        "fetch_errors": errors,
    }

# =============================================================================
# Node 5 (Day 2): Broaden Search on Thin Results (Max 2 Retries)
# =============================================================================

def broaden_search_node(state: AgentState) -> Dict[str, Any]:
    print(f"[Retry {state.get('retry_count', 0) + 1}] Broadening search...", flush=True)
    next_retry = state.get("retry_count", 0) + 1
    prev_plan = state.get("search_plan", {})

    system_prompt = (
        "The previous Adzuna job search returned too few postings.\n"
        "Create a BROADER search plan:\n"
        "- Retry 1: Use broader, more common job titles (drop strict seniority prefixes or niche modifiers) "
        "and/or widen the city to its broader metro/state.\n"
        "- Retry 2: Use the broadest standard role title and widen to state or nationwide (empty location string).\n"
        "Do NOT repeat the exact same title_variants and location from the previous plan."
    )

    context = (
        f"Retry attempt: {next_retry} of 2\n"
        f"Original role: {state.get('role')} | Location: {state.get('location')} ({state.get('country_code')})\n"
        f"Postings found so far: {len(state.get('postings', []))}\n"
        f"Previous search plan: {json.dumps(prev_plan)}"
    )

    broadened: SearchPlan = invoke_structured(SearchPlan, [
        SystemMessage(content=system_prompt),
        HumanMessage(content=context),
    ])

    return {
        "search_plan": broadened.model_dump(),
        "retry_count": next_retry,
    }


# =============================================================================
# Node 6 (Day 2): Parallel Batch Analysis Worker (invoked via Send())
# =============================================================================

def analyse_batch_node(state: BatchInputState) -> Dict[str, Any]:
    print(f"[4/6] Analysing batch #{state['batch_index']} ({len(state['batch_postings'])} postings)...", flush=True)
    

    compact_batch = [
        {
            "id": str(job.get("id", "")),
            "title": job.get("title", ""),
            "company": job.get("company", ""),
            "description": (job.get("description") or "")[:300],
        }
        for job in state["batch_postings"]
    ]

    system_prompt = (
        "You are a job market analyst processing a batch of job postings.\n"
        "For EVERY posting in the batch:\n"
        "1. Return its exact `posting_id`.\n"
        "2. Set `is_relevant=True` if the posting genuinely fits the target role; "
        "`False` if it is clearly a different profession/role.\n"
        "3. Extract distinct technical, tool, and domain skills explicitly mentioned in the title or description "
        "(use standard canonical names like 'Python', 'SQL', 'PostgreSQL', 'Power BI', 'AWS', 'React'). "
        "Do not invent skills not supported by the text."
    )

    user_prompt = (
        f"Target role: {state['role']}\n"
        f"Target location: {state['location']}\n"
        f"Optional details: {state['optional_details']}\n\n"
        f"Postings batch #{state['batch_index']}:\n"
        f"{json.dumps(compact_batch, ensure_ascii=False)}"
    )

    result: BatchExtractionResult = invoke_structured(BatchExtractionResult, [
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_prompt),
    ])

    return {
        "batch_analyses": [
            {
                "batch_index": state["batch_index"],
                "extractions": [e.model_dump() for e in result.extractions],
            }
        ]
    }


# =============================================================================
# Node 7 (Day 2): Deterministic Merge & Math
# =============================================================================

def merge_analysis_node(state: AgentState) -> Dict[str, Any]:
    print("[5/6] Merging metrics...", flush=True)
    metrics = compute_market_metrics(
        postings=state.get("postings", []),
        batch_analyses=state.get("batch_analyses", []),
        country_code=state.get("country_code", "us"),
    )
    return {"analysis_metrics": metrics}


# =============================================================================
# Node 8 (Day 2): Write Structured Market Brief (JSON + Markdown)
# =============================================================================

def write_brief_node(state: AgentState) -> Dict[str, Any]:
    print("[6/6] Writing market brief...", flush=True)
    

    metrics = state.get("analysis_metrics", {})
    clarifying_qa = (
        f"Q: {state.get('clarifying_questions')} | A: {state.get('user_answers')}"
        if state.get("user_answers")
        else "None needed (request was clear)."
    )

    system_prompt = (
        "You are a senior Talent Market Intelligence analyst writing an actionable hiring brief for a recruiter.\n"
        "STRICT GROUNDING RULES:\n"
        "- Use ONLY the numbers provided in `analysis_metrics`. Never invent counts, percentages, or salaries.\n"
        "- Use the exact confidence tags provided in `analysis_metrics.confidence` "
        "(use `demand_and_skills` for demand/employer/skill insights and `compensation` for pay insights).\n"
        "- If `disclosed_count` is 0 or very low, explicitly state that salary evidence is thin rather than guessing.\n"
        "- Include all `assumptions` and any `fetch_errors` inside `run_notes.assumptions_and_caveats`.\n"
        "- Keep tone crisp, practical, and recruiter-ready."
    )

    payload = {
        "raw_request": state.get("raw_request"),
        "clarified_scope": {
            "role": state.get("role"),
            "location": state.get("location"),
            "country_code": state.get("country_code"),
            "optional_details": state.get("optional_details"),
        },
        "clarifying_qa": clarifying_qa,
        "retries_performed": state.get("retry_count", 0),
        "fetch_errors": state.get("fetch_errors", []),
        "analysis_metrics": metrics,
    }

    brief: MarketBrief = invoke_structured(MarketBrief, [
        SystemMessage(content=system_prompt),
        HumanMessage(content=f"Generate the structured MarketBrief from this data:\n{json.dumps(payload, indent=2)}"),
    ])

    brief_dict = brief.model_dump()
    brief_md = render_brief_markdown(brief_dict)

    return {
        "market_brief": brief_dict,
        "market_brief_markdown": brief_md,
    }