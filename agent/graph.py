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

from agent.nodes import (
    clarify_node,
    fetch_postings_node,
    intake_node,
    plan_search_node,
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


def build_graph():
    """Construct and compile the LangGraph StateGraph with an in-memory checkpointer."""
    builder = StateGraph(AgentState)

    # Register each node
    builder.add_node("intake", intake_node)
    builder.add_node("clarify", clarify_node)
    builder.add_node("plan_search", plan_search_node)
    builder.add_node("fetch_postings", fetch_postings_node)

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
    builder.add_edge("plan_search", "fetch_postings")

    # Temporary Day 1 endpoint; Day 2 will route from here to retry-check and analysis
    builder.add_edge("fetch_postings", END)

    # MemorySaver stores graph checkpoints per thread_id so interrupt() can pause & resume
    checkpointer = MemorySaver()
    return builder.compile(checkpointer=checkpointer)