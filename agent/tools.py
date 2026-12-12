"""
LangChain tool definitions for fetching live job postings from the Adzuna API.
"""

import os
from typing import Any, Dict, List
import requests
from dotenv import load_dotenv
from langchain_core.tools import tool

# Load ADZUNA_APP_ID and ADZUNA_APP_KEY from .env
load_dotenv()

# Adzuna uses country-specific API endpoints; restrict to supported codes
SUPPORTED_COUNTRIES = {
    "us", "gb", "in", "ca", "au", "de", "fr", "nl", "sg", "nz", "za", "br"
}


@tool
def fetch_adzuna_jobs(
    query: str,
    location: str = "",
    country: str = "us",
    results_per_page: int = 20,
    page: int = 1,
) -> Dict[str, Any]:
    """
    Search for active job postings using the Adzuna Jobs API.

    Args:
        query: Job title or keywords to search for (e.g., "Data Analyst", "Software Engineer").
        location: City, state, or region (e.g., "Bangalore", "Austin, TX"). Leave empty for nationwide.
        country: Two-letter ISO country code supported by Adzuna (e.g., "us", "in", "gb"). Defaults to "us".
        results_per_page: Number of postings to fetch per request (1 to 50). Defaults to 20.
        page: Page number to fetch (starts at 1).

    Returns:
        A dictionary containing total_available, fetched_count, country, postings (list of cleaned job dicts),
        and an optional error message if the request failed.
    """
    app_id = os.getenv("ADZUNA_APP_ID")
    app_key = os.getenv("ADZUNA_APP_KEY")

    # Fail gracefully if credentials are missing instead of crashing the graph
    if not app_id or not app_key:
        return {
            "error": "Missing ADZUNA_APP_ID or ADZUNA_APP_KEY in .env file.",
            "total_available": 0,
            "fetched_count": 0,
            "postings": [],
        }

    country_code = country.lower().strip()
    if country_code not in SUPPORTED_COUNTRIES:
        return {
            "error": f"Unsupported country code '{country_code}'. Supported: {sorted(SUPPORTED_COUNTRIES)}",
            "total_available": 0,
            "fetched_count": 0,
            "postings": [],
        }

    url = f"https://api.adzuna.com/v1/api/jobs/{country_code}/search/{page}"
    params = {
        "app_id": app_id,
        "app_key": app_key,
        "results_per_page": min(max(results_per_page, 1), 50),  # Clamp to Adzuna's 1..50 bounds
        "what": query.strip(),
        "content-type": "application/json",
    }
    if location.strip():
        params["where"] = location.strip()

    # Make the HTTP request with timeout and rate-limit handling
    try:
        response = requests.get(
            url,
            params=params,
            headers={"Accept": "application/json"},
            timeout=15,
        )
        if response.status_code == 429:
            return {
                "error": "Adzuna API rate limit reached (HTTP 429). Try again shortly.",
                "total_available": 0,
                "fetched_count": 0,
                "postings": [],
            }
        response.raise_for_status()
        data = response.json()
    except requests.exceptions.Timeout:
        return {
            "error": "Adzuna API request timed out after 15 seconds.",
            "total_available": 0,
            "fetched_count": 0,
            "postings": [],
        }
    except requests.exceptions.RequestException as exc:
        return {
            "error": f"Adzuna API request failed: {exc}",
            "total_available": 0,
            "fetched_count": 0,
            "postings": [],
        }

    # Keep only the fields needed for analysis so we don't bloat state or LLM prompts
    cleaned_postings: List[Dict[str, Any]] = []
    for item in data.get("results", []):
        cleaned_postings.append({
            "id": str(item.get("id", "")),
            "title": item.get("title", ""),
            "company": item.get("company", {}).get("display_name", "Unknown"),
            "location": item.get("location", {}).get("display_name", ""),
            "salary_min": item.get("salary_min"),
            "salary_max": item.get("salary_max"),
            "salary_is_predicted": item.get("salary_is_predicted"),
            "created": item.get("created", ""),
            "description": item.get("description", ""),
            "url": item.get("redirect_url", ""),
        })

    return {
        "total_available": data.get("count", 0),
        "fetched_count": len(cleaned_postings),
        "country": country_code,
        "postings": cleaned_postings,
    }


if __name__ == "__main__":
    # Standalone sanity check: run `python agent/tools.py` to test your Adzuna keys directly
    sample = fetch_adzuna_jobs.invoke({
        "query": "Data Analyst",
        "location": "Bangalore",
        "country": "in",
        "results_per_page": 5,
    })
    print("Error:", sample.get("error"))
    print("Total available on Adzuna:", sample.get("total_available"))
    print("Fetched:", sample.get("fetched_count"))
    if sample.get("postings"):
        first = sample["postings"][0]
        print("Sample posting:", first["title"], "|", first["company"], "|", first["location"])