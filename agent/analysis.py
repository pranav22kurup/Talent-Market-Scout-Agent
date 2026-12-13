"""
Deterministic market analysis utilities and Markdown brief renderer.
All numeric metrics (demand, pay disclosure, salary IQR, skill frequencies)
are computed in Python so the LLM never hallucinates figures.
"""

from collections import Counter
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple


COUNTRY_CURRENCY = {
    "us": "USD",
    "in": "INR",
    "gb": "GBP",
    "ca": "CAD",
    "au": "AUD",
    "de": "EUR",
    "fr": "EUR",
    "nl": "EUR",
    "sg": "SGD",
    "nz": "NZD",
    "za": "ZAR",
    "br": "BRL",
}

# Common skill aliases merged before counting
SKILL_ALIASES = {
    "postgres": "PostgreSQL",
    "postgresql": "PostgreSQL",
    "powerbi": "Power BI",
    "power bi": "Power BI",
    "ms excel": "Excel",
    "microsoft excel": "Excel",
    "excel": "Excel",
    "js": "JavaScript",
    "javascript": "JavaScript",
    "ts": "TypeScript",
    "typescript": "TypeScript",
    "py": "Python",
    "python": "Python",
    "sql": "SQL",
    "mysql": "MySQL",
    "sql server": "SQL Server",
    "ms sql": "SQL Server",
    "mssql": "SQL Server",
    "aws": "AWS",
    "amazon web services": "AWS",
    "gcp": "GCP",
    "google cloud": "GCP",
    "google cloud platform": "GCP",
    "azure": "Azure",
    "k8s": "Kubernetes",
    "kubernetes": "Kubernetes",
    "docker": "Docker",
    "reactjs": "React",
    "react.js": "React",
    "react": "React",
    "nodejs": "Node.js",
    "node.js": "Node.js",
    "node": "Node.js",
    "ci/cd": "CI/CD",
    "cicd": "CI/CD",
    "ml": "Machine Learning",
    "machine learning": "Machine Learning",
    "ai": "AI",
    "tableau": "Tableau",
    "git": "Git",
    "java": "Java",
    "c++": "C++",
    "c#": "C#",
    "go": "Go",
    "golang": "Go",
    "snowflake": "Snowflake",
    "spark": "Apache Spark",
    "pyspark": "PySpark",
    "airflow": "Apache Airflow",
    "dbt": "dbt",
    "rest api": "REST APIs",
    "rest apis": "REST APIs",
}


def canonicalize_skill(skill: str) -> str:
    """Normalize casing and merge common spelling variants."""
    cleaned = " ".join(skill.strip().split())
    if not cleaned:
        return ""
    lower = cleaned.lower()
    if lower in SKILL_ALIASES:
        return SKILL_ALIASES[lower]
    return cleaned


def _is_predicted_salary(flag: Any) -> bool:
    """Adzuna sets salary_is_predicted to 1 or '1' when pay is model-estimated."""
    if flag is None:
        return False
    return str(flag).strip().lower() in {"1", "true", "yes"}


def _normalize_to_annual(amount: float, country_code: str) -> Tuple[float, Optional[str]]:
    """
    Convert obvious hourly or monthly figures into annual compensation.
    Returns (annual_amount, assumption_note_if_converted).
    """
    if country_code == "in":
        # INR: figures under 150,000 are almost certainly monthly
        if 0 < amount < 150_000:
            return amount * 12, "Normalized INR salaries below 150,000 as monthly (x12)."
        return amount, None

    # Western markets (USD, GBP, EUR, CAD, AUD, SGD, NZD)
    if 0 < amount < 250:
        return amount * 2080, "Normalized hourly rates (<250) to annual (x2,080 hours)."
    if 250 <= amount < 15_000:
        return amount * 12, "Normalized monthly salaries (250–14,999) to annual (x12)."
    return amount, None


def _percentile(sorted_vals: List[float], p: float) -> float:
    """Compute linear-interpolated percentile p (0..100) on a non-empty sorted list."""
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    k = (len(sorted_vals) - 1) * (p / 100.0)
    f = int(k)
    c = min(f + 1, len(sorted_vals) - 1)
    if f == c:
        return sorted_vals[f]
    return sorted_vals[f] + (k - f) * (sorted_vals[c] - sorted_vals[f])


def _confidence_tag(count: int, high_threshold: int, medium_threshold: int) -> str:
    if count >= high_threshold:
        return "High"
    if count >= medium_threshold:
        return "Medium"
    return "Low"


def compute_market_metrics(
    postings: List[Dict[str, Any]],
    batch_analyses: List[Dict[str, Any]],
    country_code: str,
) -> Dict[str, Any]:
    """
    Merge parallel batch extractions with raw postings and compute deterministic
    demand, compensation, recency, employer, and skill metrics.
    """
    # Map posting_id -> extraction dict from parallel LLM batches
    extraction_by_id: Dict[str, Dict[str, Any]] = {}
    for batch in batch_analyses:
        for item in batch.get("extractions", []):
            pid = str(item.get("posting_id", ""))
            if pid:
                extraction_by_id[pid] = item

    # Filter to relevant postings (default to True if an ID was missed by the LLM)
    relevant_postings: List[Dict[str, Any]] = []
    filtered_out_count = 0
    for job in postings:
        pid = str(job.get("id", ""))
        ext = extraction_by_id.get(pid)
        if ext is not None and not ext.get("is_relevant", True):
            filtered_out_count += 1
            continue
        relevant_postings.append(job)

    total_fetched = len(postings)
    total_relevant = len(relevant_postings)
    currency = COUNTRY_CURRENCY.get(country_code.lower(), "USD")
    assumptions: List[str] = [
        "Skill counts are extracted from Adzuna API description snippets rather than full job descriptions, so actual skill prevalence may be higher."
    ]

    # 1. Recency & Top Employers
    now = datetime.now(timezone.utc)
    last_7d = 0
    last_30d = 0
    employer_counts: Counter = Counter()
    title_counts: Counter = Counter()

    for job in relevant_postings:
        company = (job.get("company") or "").strip()
        if company and company.lower() != "unknown":
            employer_counts[company] += 1

        title = (job.get("title") or "").strip()
        if title:
            title_counts[title] += 1

        created_raw = job.get("created") or ""
        if created_raw:
            try:
                created_dt = datetime.fromisoformat(created_raw.replace("Z", "+00:00"))
                age = now - created_dt
                if age <= timedelta(days=7):
                    last_7d += 1
                if age <= timedelta(days=30):
                    last_30d += 1
            except ValueError:
                pass

    # 2. Compensation (strictly separating employer-disclosed vs Adzuna predicted)
    disclosed_midpoints: List[float] = []
    predicted_count = 0
    norm_notes = set()

    for job in relevant_postings:
        s_min = job.get("salary_min")
        s_max = job.get("salary_max")
        if s_min is None and s_max is None:
            continue

        if _is_predicted_salary(job.get("salary_is_predicted")):
            predicted_count += 1
            continue

        vals = [float(v) for v in (s_min, s_max) if v is not None and float(v) > 0]
        if not vals:
            continue

        raw_mid = sum(vals) / len(vals)
        annual_mid, note = _normalize_to_annual(raw_mid, country_code.lower())
        if note:
            norm_notes.add(note)
        disclosed_midpoints.append(annual_mid)

    assumptions.extend(sorted(norm_notes))
    if predicted_count > 0:
        assumptions.append(
            f"Excluded {predicted_count} Adzuna model-predicted salary estimates from compensation bands."
        )
    if filtered_out_count > 0:
        assumptions.append(
            f"Filtered out {filtered_out_count} off-target postings during relevance screening."
        )
    if total_relevant < 15:
        assumptions.append(
            f"Thin sample warning: only {total_relevant} relevant postings available after search/retries."
        )

    disclosed_count = len(disclosed_midpoints)
    disclosure_rate_pct = round((disclosed_count / total_relevant) * 100, 1) if total_relevant else 0.0

    salary_stats: Dict[str, Any] = {
        "currency": currency,
        "period": "annual",
        "disclosed_count": disclosed_count,
        "predicted_excluded_count": predicted_count,
        "disclosure_rate_pct": disclosure_rate_pct,
        "median": None,
        "p25": None,
        "p75": None,
        "min": None,
        "max": None,
    }
    if disclosed_midpoints:
        disclosed_midpoints.sort()
        salary_stats.update({
            "median": round(_percentile(disclosed_midpoints, 50)),
            "p25": round(_percentile(disclosed_midpoints, 25)),
            "p75": round(_percentile(disclosed_midpoints, 75)),
            "min": round(disclosed_midpoints[0]),
            "max": round(disclosed_midpoints[-1]),
        })

    # 3. Skills (counted at most ONCE per posting after canonicalization)
    skill_counter: Counter = Counter()
    for job in relevant_postings:
        pid = str(job.get("id", ""))
        raw_skills = extraction_by_id.get(pid, {}).get("skills", [])
        unique_posting_skills = {
            canonicalize_skill(s) for s in raw_skills if canonicalize_skill(s)
        }
        for skill in unique_posting_skills:
            skill_counter[skill] += 1

    top_skills = [
        {
            "skill": skill,
            "count": count,
            "share_pct": round((count / total_relevant) * 100, 1) if total_relevant else 0.0,
        }
        for skill, count in skill_counter.most_common(12)
    ]

    # 4. Explicit deterministic confidence tags
    confidence = {
        "demand_and_skills": _confidence_tag(total_relevant, high_threshold=25, medium_threshold=10),
        "compensation": _confidence_tag(disclosed_count, high_threshold=15, medium_threshold=5),
    }

    return {
        "total_fetched": total_fetched,
        "filtered_out_count": filtered_out_count,
        "total_relevant": total_relevant,
        "recency": {
            "posted_last_7_days": last_7d,
            "posted_last_30_days": last_30d,
        },
        "top_employers": [
            {"company": comp, "count": cnt} for comp, cnt in employer_counts.most_common(5)
        ],
        "top_titles": [
            {"title": t, "count": cnt} for t, cnt in title_counts.most_common(5)
        ],
        "compensation": salary_stats,
        "top_skills": top_skills,
        "confidence": confidence,
        "assumptions": assumptions,
    }


def render_brief_markdown(brief: Dict[str, Any]) -> str:
    """Convert a validated MarketBrief dict into a clean, readable Markdown report."""
    lines = [
        f"# {brief['title']}",
        "",
        "## Summary",
        brief["summary"],
        "",
        "## Key Market Insights",
    ]

    for item in brief.get("insights", []):
        lines.append(
            f"- **{item['category']}** *(Confidence: {item['confidence']})*: "
            f"{item['finding']} *(Evidence: {item['evidence']})*"
        )

    rec = brief.get("recommendations", {})
    skills_str = ", ".join(rec.get("top_skills_for_jd", []))
    lines.extend([
        "",
        "## Recommendations",
        f"- **Suggested Job Title:** {rec.get('suggested_job_title', 'N/A')}",
        f"- **Target Salary Band:** {rec.get('salary_band', 'N/A')}",
        f"- **Top Skills for JD:** {skills_str}",
        f"- **Sourcing Tip:** {rec.get('sourcing_tip', 'N/A')}",
        "",
        "## Hiring Outlook",
        f"**{brief.get('hiring_outlook', {}).get('rating', 'N/A')}** — "
        f"{brief.get('hiring_outlook', {}).get('reason', '')}",
        "",
        "## Run Notes",
    ])

    notes = brief.get("run_notes", {})
    lines.extend([
        f"- **Clarifying Q&A:** {notes.get('clarifying_qa', 'None needed')}",
        f"- **Postings Analysed:** {notes.get('postings_analysed', 0)}",
        f"- **Search Retries Performed:** {notes.get('retries_performed', 0)}",
    ])

    caveats = notes.get("assumptions_and_caveats", [])
    if caveats:
        lines.append("- **Assumptions & Caveats:**")
        for c in caveats:
            lines.append(f"  - {c}")

    return "\n".join(lines) + "\n"