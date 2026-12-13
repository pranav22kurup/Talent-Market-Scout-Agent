"""
LangGraph StateGraph wiring for the Talent Market Scout Agent (Day 1 Skeleton).

Flow:
  START -> intake -> [is_clear?]
                       |-- False -> clarify (interrupts for user input) -> plan_search
                       |-- True  -> plan_search
                                      -> fetch_postings -> END (Day 2 extends from here)
"""

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from typing import List, Union
from langgraph.types import Send
from agent.nodes import (
    analyse_batch_node,
    broaden_search_node,
    clarify_node,
    fetch_postings_node,
    intake_node,
    merge_analysis_node,
    plan_search_node,
    write_brief_node,
    approve_plan_node,
)
from agent.state import AgentState


def route_after_intake(state: AgentState) -> str:
    """
    Conditional edge router after `intake`.
    Returns the name of the next node based on whether the request was clear.
    """
    if state.get("is_clear"):
        return "plan_search"
    return "clarify"

MIN_POSTINGS_THRESHOLD = 15
MAX_RETRIES = 2
BATCH_SIZE = 20


def route_after_fetch(state: AgentState) -> Union[str, List[Send]]:
    postings = state.get("postings", [])
    retry_count = state.get("retry_count", 0)

    if len(postings) < MIN_POSTINGS_THRESHOLD and retry_count < MAX_RETRIES:
        return "broaden_search"

    if not postings:
        return "merge_analysis"

    sends: List[Send] = []
    for idx, start in enumerate(range(0, len(postings), BATCH_SIZE), start=1):
        chunk = postings[start : start + BATCH_SIZE]
        sends.append(
            Send(
                "analyse_batch",
                {
                    "batch_index": idx,
                    "batch_postings": chunk,
                    "role": state.get("role") or "",
                    "location": state.get("location") or "",
                    "optional_details": state.get("optional_details", {}),
                },
            )
        )
    return sends

def build_graph():
    """Construct and compile the LangGraph StateGraph with an in-memory checkpointer."""
    builder = StateGraph(AgentState)

    # Register each node
    builder.add_node("intake", intake_node)
    builder.add_node("clarify", clarify_node)
    builder.add_node("plan_search", plan_search_node)
    builder.add_node("approve_plan", approve_plan_node)
    builder.add_node("fetch_postings", fetch_postings_node)
    builder.add_node("broaden_search", broaden_search_node)
    builder.add_node("analyse_batch", analyse_batch_node)
    builder.add_node("merge_analysis", merge_analysis_node)
    builder.add_node("write_brief", write_brief_node)

    # Wire the edges
    builder.add_edge(START, "intake")
    builder.add_conditional_edges(
        "intake",
        route_after_intake,
        {
            "clarify": "clarify",
            "plan_search": "plan_search",
        },
    )
    builder.add_edge("clarify", "plan_search")
    builder.add_edge("plan_search", "approve_plan")
    builder.add_edge("approve_plan", "fetch_postings")

    # Day 2 will route from here to retry-check and analysis
    builder.add_conditional_edges(
        "fetch_postings",
        route_after_fetch,
        ["broaden_search", "analyse_batch", "merge_analysis"],
    )
    builder.add_edge("broaden_search", "fetch_postings")
    builder.add_edge("analyse_batch", "merge_analysis")
    builder.add_edge("merge_analysis", "write_brief")
    builder.add_edge("write_brief", END)

    # MemorySaver stores graph checkpoints per thread_id so interrupt() can pause & resume
    checkpointer = MemorySaver()
    return builder.compile(checkpointer=checkpointer)