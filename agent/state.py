"""
State and structured-output schemas for the Talent Market Scout Agent.

- Pydantic models define the exact JSON shape Gemini must return.
- AgentState (TypedDict) is the shared state passed from node to node in LangGraph.
"""

from typing import Any, Dict, List, Optional, TypedDict
from pydantic import BaseModel, Field


# =============================================================================
# 1. Pydantic Models (used with llm.with_structured_output(...))
# =============================================================================

class OptionalDetails(BaseModel):
    """Structured container for optional hiring constraints mentioned by the user."""
    seniority: Optional[str] = Field(
        default=None,
        description="Experience level if mentioned (e.g., 'Junior', 'Mid-level', 'Senior', 'Staff').",
    )
    work_mode: Optional[str] = Field(
        default=None,
        description="Work arrangement if mentioned (e.g., 'Remote', 'Hybrid', 'On-site').",
    )
    currency: Optional[str] = Field(
        default=None,
        description="Preferred reporting currency if mentioned (e.g., 'USD', 'INR', 'GBP').",
    )
    notes: Optional[str] = Field(
        default=None,
        description="Any other relevant hiring constraint (e.g., industry, domain, contract type).",
    )


class IntakeResult(BaseModel):
    """Structured output returned by the LLM after inspecting a hiring request."""
    role: Optional[str] = Field(
        default=None,
        description="Extracted job role/title (e.g., 'Data Analyst', 'Software Engineer').",
    )
    location: Optional[str] = Field(
        default=None,
        description="Extracted city, metro, or region (e.g., 'Bangalore', 'Austin, TX').",
    )
    country_code: str = Field(
        default="us",
        description=(
            "Two-letter ISO country code supported by Adzuna: "
            "us, in, gb, ca, au, de, fr, nl, sg, nz, za, br."
        ),
    )
    optional_details: OptionalDetails = Field(
        default_factory=OptionalDetails,
        description="Optional details extracted from the request (seniority, work mode, currency, notes).",
    )
    is_clear: bool = Field(
        description=(
            "True ONLY if both the specific role discipline AND specific hiring location "
            "(city/metro or explicit remote region) are clear enough to search. "
            "False if the role is too generic (e.g., 'Engineer') or location is too broad/missing (e.g., 'Texas')."
        ),
    )
    clarifying_questions: List[str] = Field(
        default_factory=list,
        description="1 to 3 concise, targeted clarifying questions when is_clear is False. Empty list if True.",
    )


class SearchPlan(BaseModel):
    """Structured search plan drafted before calling the Adzuna Jobs API."""
    title_variants: List[str] = Field(
        description="1 to 2 realistic job title search queries matching how employers post this role.",
    )
    location: str = Field(
        description="Clean location string to pass to Adzuna's `where` parameter (e.g., 'Bangalore', 'Austin, TX').",
    )
    country_code: str = Field(
        description="Two-letter Adzuna country code (e.g., 'in', 'us', 'gb').",
    )
    target_postings: int = Field(
        default=30,
        description="Target number of postings to collect on this pass (typically 20 to 50).",
    )
    rationale: str = Field(
        description="One-sentence justification of why these title variants and location were chosen.",
    )


# =============================================================================
# 2. LangGraph Shared State Schema
# =============================================================================

class AgentState(TypedDict):
    """
    Shared state passed across all LangGraph nodes.
    Each node reads what it needs and returns a dict with only the keys it updates.
    """
    # Step 1: Intake fields
    raw_request: str                     # Original user prompt, e.g., "Engineer, Texas"
    role: Optional[str]                  # Parsed/clarified job role
    location: Optional[str]              # Parsed/clarified location
    country_code: str                    # Two-letter country code required by Adzuna URL
    optional_details: Dict[str, Any]     # Seniority, work_mode, currency, notes

    # Step 2: Human-in-the-loop clarification fields
    is_clear: bool                       # Routing flag: True -> plan_search, False -> clarify
    clarifying_questions: List[str]      # 1-3 questions shown to the user if ambiguous
    user_answers: Optional[str]          # Raw text answer supplied when resuming the graph

    # Step 3: Search plan & fetched job postings
    search_plan: Dict[str, Any]          # Serialized SearchPlan dict
    postings: List[Dict[str, Any]]       # Deduplicated job postings fetched from Adzuna
    fetch_errors: List[str]              # Non-fatal API warnings/errors recorded for transparency
    retry_count: int                     # Tracks broaden-and-retry attempts (used on Day 2, max 2)kkkk