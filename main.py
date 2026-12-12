"""
CLI entry point to run and test the Day 1 Talent Market Scout Agent.

Usage:
    python main.py
"""

import uuid
from langgraph.types import Command
from agent.graph import build_graph


def run_scout(hiring_request: str) -> None:
    """Execute one full run of the agent, handling human-in-the-loop pause/resume."""
    graph = build_graph()

    # Each run needs a unique thread_id so MemorySaver can track its checkpoint state
    thread_id = f"run-{uuid.uuid4().hex[:8]}"
    config = {"configurable": {"thread_id": thread_id}}

    # Initialize every field of AgentState cleanly
    initial_state = {
        "raw_request": hiring_request,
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
    }

    print(f"\n--- Starting Talent Market Scout (thread: {thread_id}) ---")
    print(f"Request: {hiring_request}\n")

    # Step 1: Invoke the graph until it finishes OR hits interrupt()
    result = graph.invoke(initial_state, config=config)

    # Step 2: Check if the graph paused inside `clarify_node`
    if "__interrupt__" in result:
        payload = result["__interrupt__"][0].value
        print(payload.get("message", "Clarification needed:"))
        for idx, question in enumerate(payload.get("questions", []), start=1):
            print(f"  {idx}. {question}")

        # Collect the user's answer and resume on the EXACT SAME thread_id config
        user_answer = input("\nYour answer: ").strip()
        print("\nResuming agent with your answers...\n")
        result = graph.invoke(Command(resume=user_answer), config=config)

    # Step 3: Display Day 1 verification output
    print("=== Clarified Scope ===")
    print(f"Role:             {result.get('role')}")
    print(f"Location:         {result.get('location')} ({result.get('country_code')})")
    print(f"Optional Details: {result.get('optional_details')}")

    print("\n=== Search Plan ===")
    plan = result.get("search_plan", {})
    print(f"Title Variants:   {plan.get('title_variants')}")
    print(f"Location Query:   {plan.get('location')} ({plan.get('country_code')})")
    print(f"Rationale:        {plan.get('rationale')}")

    postings = result.get("postings", [])
    print(f"\n=== Fetched {len(postings)} Unique Postings (showing up to 5) ===")
    for job in postings[:5]:
        if job.get("salary_min") or job.get("salary_max"):
            salary_str = f"{job.get('salary_min')} - {job.get('salary_max')}"
        else:
            salary_str = "Not disclosed"
        print(f"- {job['title']} | {job['company']} | {job['location']} | Salary: {salary_str}")

    if result.get("fetch_errors"):
        print("\n=== Fetch Warnings / Errors ===")
        for err in result["fetch_errors"]:
            print(f"- {err}")


if __name__ == "__main__":
    request = input(
        "Enter hiring request (e.g., 'Data Analyst, Bangalore' or 'Engineer, Texas'): "
    ).strip()
    if request:
        run_scout(request)