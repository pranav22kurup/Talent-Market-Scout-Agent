"""
CLI entry point to run and test the Day 1 Talent Market Scout Agent.

Usage:
    python main.py
"""
import json
import os
import re
import uuid
from langgraph.types import Command
from agent.graph import build_graph

def _slugify(text: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", text.lower()).strip("_")
    return slug[:50] or "market_brief"

def run_scout(hiring_request: str) -> None:
    """Execute one full run of the agent, handling human-in-the-loop pause/resume."""
    graph = build_graph()

    # Each run needs a unique thread_id so MemorySaver can track its checkpoint state
    thread_id = f"run-{uuid.uuid4().hex[:8]}"
    config = {
        "configurable": {"thread_id": thread_id},
        "max_concurrency": 2,
    }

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
        "batch_analyses": [],
        "analysis_metrics": {},
        "market_brief": {},
        "market_brief_markdown": "",
    }

    print(f"\n--- Starting Talent Market Scout (thread: {thread_id}) ---")
    print(f"Request: {hiring_request}\n")

    # Step 1: Invoke the graph until it finishes OR hits interrupt()
    result = graph.invoke(initial_state, config=config)

    # Step 2: Handle one or more Human-in-the-Loop pauses (clarify and/or approve_plan)
    while "__interrupt__" in result:
        payload = result["__interrupt__"][0].value
        pause_type = payload.get("type", "clarify")

        if pause_type == "approve_plan":
            plan = payload.get("search_plan", {})
            print("\n" + payload.get("message", "Review search plan:"))
            print(f"  Title Variants: {plan.get('title_variants')}")
            print(f"  Location:       {plan.get('location')} ({plan.get('country_code')})")
            print(f"  Rationale:      {plan.get('rationale')}")
            user_input = input("\nPress Enter to approve, or type edits (e.g., 'use Senior Data Analyst'): ").strip()
            print("\nResuming with approved search plan...\n")
            result = graph.invoke(Command(resume=user_input or "approve"), config=config)
        else:
            print(payload.get("message", "Clarification needed:"))
            for idx, question in enumerate(payload.get("questions", []), start=1):
                print(f"  {idx}. {question}")
            user_answer = input("\nYour answer: ").strip()
            print("\nResuming agent with your answers...\n")
            result = graph.invoke(Command(resume=user_answer), config=config)


    # Step 3: Display final brief and save JSON + Markdown outputs
    brief_md = result.get("market_brief_markdown", "")
    brief_json = result.get("market_brief", {})
    batches_run = len(result.get("batch_analyses", []))

    print("=" * 72)
    print(brief_md)
    print("=" * 72)
    print(
        f"Stats -> Fetched: {len(result.get('postings', []))} | "
        f"Parallel batches: {batches_run} | Retries: {result.get('retry_count', 0)}"
    )

    os.makedirs("outputs", exist_ok=True)
    slug = _slugify(f"{result.get('role', 'role')}_{result.get('location', 'loc')}")
    json_path = os.path.join("outputs", f"{slug}_brief.json")
    md_path = os.path.join("outputs", f"{slug}_brief.md")

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(brief_json, f, indent=2, ensure_ascii=False)
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(brief_md)

    print(f"Saved JSON -> {json_path}")
    print(f"Saved Markdown -> {md_path}")


if __name__ == "__main__":
    request = input(
        "Enter hiring request (e.g., 'Data Analyst, Bangalore' or 'Engineer, Texas'): "
    ).strip()
    if request:
        run_scout(request)