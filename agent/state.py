"""
State and structured-output schemas for the Talent Market Scout Agent.

- Pydantic models define the exact JSON shape Gemini must return.
- AgentState (TypedDict) is the shared state passed from node to node in LangGraph.
"""
import operator
from typing import Annotated, Any, Dict, List,Literal, Optional, TypedDict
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

class PostingExtraction(BaseModel):
    posting_id: str = Field(description="Exact `id` of the job posting from the input.")
    is_relevant: bool = Field(
        description="True if the posting genuinely matches the target role; False if it is an unrelated role."
    )
    skills: List[str] = Field(
        default_factory=list,
        description=(
            "Distinct technical and domain skills mentioned in the title/description "
            "(canonical names like 'Python', 'SQL', 'PostgreSQL', 'Power BI', 'AWS'). Max 10 per posting."
        ),
    )


class BatchExtractionResult(BaseModel):
    extractions: List[PostingExtraction] = Field(
        description="One extraction entry per posting in the batch."
    )


class InsightItem(BaseModel):
    category: str = Field(description="e.g., 'Demand & Employers', 'Compensation', 'In-Demand Skills'.")
    finding: str = Field(description="Concrete, data-backed market insight grounded in the computed metrics.")
    confidence: Literal["High", "Medium", "Low"] = Field(
        description="Must match the deterministic confidence thresholds provided in the metrics."
    )
    evidence: str = Field(description="Exact posting counts/percentages supporting this finding.")


class Recommendations(BaseModel):
    suggested_job_title: str = Field(description="Recommended job title to maximize qualified applicants.")
    salary_band: str = Field(description="Recommended annual salary band in the local currency (or note if thin).")
    top_skills_for_jd: List[str] = Field(description="Top 5-7 skills to feature prominently in the JD.")
    sourcing_tip: str = Field(description="One actionable sourcing or positioning tip based on the market data.")


class HiringOutlook(BaseModel):
    rating: Literal["Favourable", "Competitive", "Hard to fill"] = Field(
        description="Overall hiring difficulty rating."
    )
    reason: str = Field(description="One-line justification grounded in volume, pay transparency, and competition.")


class RunNotes(BaseModel):
    clarifying_qa: str = Field(description="Summary of clarifying questions & user answers, or 'None needed'.")
    postings_analysed: int = Field(description="Exact count of relevant postings analysed.")
    retries_performed: int = Field(description="Number of broaden-and-retry loops executed (0 to 2).")
    assumptions_and_caveats: List[str] = Field(
        description="Thin-sample warnings, salary normalization rules, predicted-pay exclusions, or API warnings."
    )


class MarketBrief(BaseModel):
    title: str = Field(description="Brief title, e.g., 'Talent Market Brief: Data Analyst — Bangalore'.")
    summary: str = Field(description="2-3 sentence executive summary of the talent market.")
    insights: List[InsightItem] = Field(description="3 to 5 structured market insights with confidence tags.")
    recommendations: Recommendations
    hiring_outlook: HiringOutlook
    run_notes: RunNotes


class BatchInputState(TypedDict):
    """Input payload sent to each parallel `analyse_batch` worker via LangGraph Send()."""
    batch_index: int
    batch_postings: List[Dict[str, Any]]
    role: str
    location: str
    optional_details: Dict[str, Any]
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

    # Step 4: Parallel batch analysis & merged deterministic metrics
    batch_analyses: Annotated[List[Dict[str, Any]], operator.add]
    analysis_metrics: Dict[str, Any]

    # Step 5: Final brief (structured dict + rendered Markdown)
    market_brief: Dict[str, Any]
    market_brief_markdown: str