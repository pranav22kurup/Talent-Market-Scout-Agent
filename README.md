# Talent Market Scout Agent

A stateful LangGraph agent that scopes a hiring request, pauses for human clarification and search-plan approval, fetches live job postings via the Adzuna Jobs API, runs parallel batched market analysis, and produces a structured Market Brief in both **JSON** and **Markdown**.

> **Live Demo:** https://talent-market-scout-agent-8005.streamlit.app/ *(deployed via Streamlit Community Cloud)*

---

## Architecture

```mermaid
flowchart TD
    START([START]) --> intake[intake_node]
    intake -.->|is_clear = False| clarify["clarify_node (HITL Pause 1)"]
    intake -.->|is_clear = True| plan_search[plan_search_node]
    clarify --> plan_search
    plan_search --> approve_plan["approve_plan_node (HITL Pause 2)"]
    approve_plan --> fetch_postings["fetch_postings_node (@tool)"]
    fetch_postings -.->|postings < 15 & retries < 2| broaden_search[broaden_search_node]
    broaden_search --> fetch_postings
    fetch_postings -.->|0 postings after retries| merge_analysis[merge_analysis_node]
    fetch_postings -.->|Send API parallel fan-out| analyse_batch["analyse_batch_node × N"]
    analyse_batch --> merge_analysis
    merge_analysis --> write_brief[write_brief_node]
    write_brief --> END([END])
```

*(You can also regenerate the live compiled graph diagram at any time by running: `python -c "from agent.graph import build_graph; print(build_graph().get_graph().draw_mermaid())"`.)*

### Graph Walkthrough

1. **Intake (`intake_node`):** Extracts `role`, `location`, `country_code`, and optional constraints (`seniority`, `work_mode`, `currency`, `notes`) using Pydantic structured output. Sets `is_clear=False` and drafts 1–3 targeted questions if the role discipline or location is too broad.
2. **Human-in-the-Loop Pause 1 — Clarification (`clarify_node`):** Pauses execution with LangGraph's `interrupt()` before any LLM call or side effect, persists state with `MemorySaver`, and resumes on the exact same `thread_id` via `Command(resume=...)` to merge the user's answer into scope.
3. **Search Planning (`plan_search_node`):** Drafts 1–2 employer-aligned job title variants and a clean location query.
4. **Human-in-the-Loop Pause 2 — Search Plan Approval (`approve_plan_node`):** Pauses a second time before hitting the Jobs API so the user can approve the drafted plan as-is or edit title variants, location, or country code (via structured form fields in the Web UI or free-text instructions in the CLI).
5. **Tool Calling & Deduplication (`fetch_postings_node`):** Binds `fetch_adzuna_jobs` (`@tool`) to Gemini so the model issues tool calls, and deduplicates results by **both** Adzuna job ID and normalized `(title, company, location)` fingerprint to eliminate reposts.
6. **Adaptive Retry Loop (`broaden_search_node`):** If fewer than 15 unique postings return and `retry_count < 2`, automatically broadens title variants and/or geographic scope and loops directly back to `fetch_postings` (without re-interrupting the user). After 2 retries, proceeds and logs a thin-sample caveat.
7. **Parallel Map-Reduce Analysis (`analyse_batch_node` + `merge_analysis_node`):** Fans out chunks of 20 postings in parallel using LangGraph's `Send` API (collected via an `operator.add` reducer) for relevance screening and skill extraction, then merges everything with deterministic Python math in `agent/analysis.py`.
8. **Structured Brief (`write_brief_node`):** Synthesizes the computed metrics into a schema-validated `MarketBrief` JSON object and renders a clean, recruiter-ready Markdown report.

---

## Setup & Usage

### Prerequisites
* Python 3.10+
* [Adzuna Developer API](https://developer.adzuna.com/) credentials (`ADZUNA_APP_ID`, `ADZUNA_APP_KEY`)
* [Google AI Studio](https://aistudio.google.com/) API key (`GOOGLE_API_KEY`)

### Installation
```bash
git clone https://github.com/pranav22kurup/Talent-Market-Scout-Agent.git
cd talent-market-scout

python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

### Environment Configuration
Copy `.env.example` to `.env` and fill in your credentials:
```env
ADZUNA_APP_ID=your_app_id
ADZUNA_APP_KEY=your_app_key
GOOGLE_API_KEY=your_google_ai_studio_key
GEMINI_MODEL=gemini-3.5-flash-lite
GEMINI_FALLBACK_MODEL=gemini-4-hydrogen
```

### Run via Web UI (Streamlit)
```bash
streamlit run app.py
```
The Streamlit UI keeps the compiled `MemorySaver` graph in `st.session_state` so both pauses (Clarification and Search Plan Approval) resume cleanly on the same `thread_id`, and provides one-click `.md` and `.json` downloads.

### Run via CLI
```bash
python main.py
```
Each CLI run prints the finished Markdown brief to the terminal and saves both `<slug>_brief.json` and `<slug>_brief.md` inside `outputs/`.

### Example Prompts to Try
* **Clear request:** `Data Analyst, Bangalore` *(skips Pause 1, hits Pause 2 for search-plan approval)*
* **Ambiguous request:** `Engineer, Texas` *(triggers both Pause 1 clarification and Pause 2 search-plan approval)*
* **Thin/niche request:** `Staff Rust Compiler Engineer, Mysore` *(triggers `broaden_search` retry loop and thin-sample handling)*

---

## Key Engineering Decisions & Trade-offs

* **Hybrid Deterministic + LLM Analysis:** Gemini handles semantic tasks (relevance screening and skill extraction), while pure Python (`agent/analysis.py`) computes demand volume, posting recency, top employers, pay-disclosure rates, and salary percentiles (P25 / median / P75). Zero numbers are hallucinated.
* **Automatic Fallback Model (`invoke_structured`):** All Pydantic structured-output calls run through a unified wrapper with cached LLM clients (`@lru_cache`). If the primary model (`gemini-3.5-flash-lite`) fails or returns malformed/empty output, the agent automatically falls back to `GEMINI_FALLBACK_MODEL` (`gemini-4-hydrogen` configured with `thinking_level="low"`).
* **Separating Predicted vs. Disclosed Salaries:** Adzuna populates `salary_min`/`salary_max` with model estimates (`salary_is_predicted == 1`) when employers omit pay. These are explicitly excluded from salary bands and disclosure rates and documented in `Run Notes`.
* **Compensation Normalization:** Obvious hourly (`<250`) and monthly figures are normalized to annual pay in the local currency, with every conversion rule recorded under `assumptions_and_caveats`.
* **Skill Deduplication & Canonicalization:** Spelling variants (e.g., `Postgres`/`PostgreSQL`, `PowerBI`/`Power BI`, `k8s`/`Kubernetes`) are normalized to canonical names and counted **at most once per posting**.
* **Parallel Batching (`Send` API) & Rate-Limit Safety:** Splitting postings into 20-item batches (with descriptions trimmed to 300 chars) handles 200+ postings without context-window overflow or request timeouts, while capping runtime `max_concurrency=2` respects free-tier LLM rate limits.
* **IPv4-First Networking Patch:** On networks with broken IPv6 routing (common on Windows), `httpx` can stall ~168s per fresh connection cycling through dead `AAAA` records. A lightweight, Streamlit-safe `socket.getaddrinfo` wrapper prefers IPv4 (with automatic IPv6 fallback), cutting end-to-end latency from ~6 minutes to ~15 seconds.
* **Known Data Limitation (Adzuna Snippets):** Adzuna's search endpoint returns truncated description snippets rather than full job descriptions, which can undercount skills mentioned later in a posting. This caveat is automatically surfaced in every brief's `Run Notes`.
* **Retry Threshold on Raw Postings:** The `< 15 postings` check evaluates deduplicated raw postings before LLM relevance screening to avoid spending extra LLM calls inside the retry loop.

---

## Confidence Tag Thresholds

Confidence tags in every brief are computed deterministically in `agent/analysis.py`:

| Metric Group | High | Medium | Low |
| :--- | :--- | :--- | :--- |
| **Demand, Employers & Skills** *(relevant postings)* | $\ge 25$ | $10\text{--}24$ | $< 10$ |
| **Compensation** *(employer-disclosed salaries)* | $\ge 15$ | $5\text{--}14$ | $< 5$ |

---

## Sample Outputs

Curated, verified runs are included in `samples/`:

1. **Clear request:** `samples/data_analyst_bangalore_brief.md` & `.json`
   * 40 relevant postings analysed, 0 retries, skipped HITL clarification, 37.5% pay disclosure rate.
2. **Ambiguous request (HITL):** `samples/software_engineer_austin_tx_brief.md` & `.json`
   * Paused at `interrupt()`, resumed on the same thread with `"Software Engineer, Austin"`, 59 postings analysed, 52 Adzuna model-predicted salaries excluded.
3. **Thin/niche edge case:** `samples/rust_compiler_engineer_mysore_brief.md` & `.json`
   * Triggered `broaden_search` retry, screened out 26 off-target postings, and handled 0 relevant postings gracefully with `Low` confidence tags and explicit caveats.

---

## Project Structure

```text
talent-market-scout/
├── .env.example          # Template for required environment variables
├── .gitignore
├── README.md
├── requirements.txt
├── app.py                # Minimal Streamlit Web UI (handles both HITL pauses + downloads)
├── main.py               # CLI runner with HITL pause/resume & JSON/MD export
├── agent/
│   ├── __init__.py
│   ├── state.py          # TypedDict AgentState, BatchInputState & Pydantic schemas
│   ├── tools.py          # Adzuna Jobs API @tool with timeout/429 handling
│   ├── analysis.py       # Deterministic metrics, pay normalization & MD renderer
│   ├── nodes.py          # All 9 LangGraph node functions + fallback & IPv4 patch
│   └── graph.py          # StateGraph wiring, conditional edges & Send() fan-out
└── samples/              # Verified JSON & Markdown brief outputs
```