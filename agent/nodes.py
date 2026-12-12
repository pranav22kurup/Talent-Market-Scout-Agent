"""
LangGraph node implementations for the Day 1 Talent Market Scout skeleton.

Each node function receives the current `AgentState` and returns a partial dict
containing only the state keys that node is updating.
"""

import os
from typing import Any, Dict, List
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.types import interrupt

from agent.state import AgentState, IntakeResult, SearchPlan
from agent.tools import fetch_adzuna_jobs

# Load GOOGLE_API_KEY and GEMINI_MODEL from .env
load_dotenv()


def get_llm() -> ChatGoogleGenerativeAI:
    """
    Create a Gemini chat model client using Google AI Studio credentials.
    Reads GOOGLE_API_KEY automatically from the environment.
    """
    model_name = os.getenv("GEMINI_MODEL", "gemini-4-hydrogen")
    return ChatGoogleGenerativeAI(model=model_name)


# =============================================================================
# Node 1: Intake & Ambiguity Check
# =============================================================================

def intake_node(state: AgentState) -> Dict[str, Any]:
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

    result: IntakeResult = structured_llm.invoke([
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
        "message": "I need a few quick details before searching the job market:",
        "questions": state["clarifying_questions"],
    })

    structured_llm = get_llm().with_structured_output(IntakeResult)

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

    updated: IntakeResult = structured_llm.invoke([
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
    """
    Turn the clarified hiring scope into a concrete Adzuna search plan
    with 1-2 realistic job title variants and a clean location string.
    """
    structured_llm = get_llm().with_structured_output(SearchPlan)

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

    plan: SearchPlan = structured_llm.invoke([
        SystemMessage(content=system_prompt),
        HumanMessage(content=context),
    ])

    return {"search_plan": plan.model_dump()}


# =============================================================================
# Node 4: Fetch Postings via LLM Tool Calling + Deduplication
# =============================================================================

def fetch_postings_node(state: AgentState) -> Dict[str, Any]:
    """
    Bind the `fetch_adzuna_jobs` tool to Gemini so the model decides how to call it,
    execute the requested tool calls, and deduplicate the returned postings.
    """
    plan = state["search_plan"]
    llm_with_tools = get_llm().bind_tools([fetch_adzuna_jobs])

    system_prompt = (
        "You are a jobs data fetcher. Use the `fetch_adzuna_jobs` tool to execute the search plan.\n"
        "Call `fetch_adzuna_jobs` once for each title variant in `title_variants` using the planned "
        "location, country_code, and results_per_page=20."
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