"""
data_loader.py

Ports dataLoader.ipynb into a synchronous, in-memory pipeline stage.
No pickle writes, no hardcoded Windows paths — rank.py calls load_candidates()
and passes the returned DataFrame straight into gate1.

Input: a .jsonl or .jsonl.gz file of raw candidate records
Output: a flat pandas DataFrame, one row per candidate, canonical column order
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path
from typing import Iterator, Union

import pandas as pd

PathLike = Union[str, Path]

# ── canonical schema (unchanged from dataLoader.ipynb) ──────────────────────

PROFILE_COLS = [
    "profile_anonymized_name",
    "profile_headline",
    "profile_summary",
    "profile_location",
    "profile_country",
    "profile_years_of_experience",
    "profile_current_title",
    "profile_current_company",
    "profile_current_company_size",
    "profile_current_industry",
]

# Array fields kept intact — never exploded
LIST_COLS = [
    "career_history",
    "skills",
    "education",
    "certifications",
    "languages",
]

# All 23 redrob_signals, flattened. github_activity_score (signal 16) is
# called out explicitly because the project moves it to a post-Gate-1
# scoring layer (the GitHub layer) rather than using it as an early filter.
SIGNAL_COLS = [
    "profile_completeness_score",       # 1
    "signup_date",                      # 2
    "last_active_date",                 # 3
    "open_to_work_flag",                # 4
    "profile_views_received_30d",       # 5
    "applications_submitted_30d",       # 6
    "recruiter_response_rate",          # 7
    "avg_response_time_hours",          # 8
    "skill_assessment_scores",          # 9  (dict, variable keys)
    "connection_count",                 # 10
    "endorsements_received",            # 11
    "notice_period_days",               # 12
    "expected_salary_min",              # 13a (nested -> split)
    "expected_salary_max",              # 13b (nested -> split)
    "preferred_work_mode",              # 14
    "willing_to_relocate",              # 15
    "github_activity_score",            # 16  <- consumed by github_layer.py
    "search_appearance_30d",            # 17
    "saved_by_recruiters_30d",          # 18
    "interview_completion_rate",        # 19
    "offer_acceptance_rate",            # 20
    "verified_email",                   # 21
    "verified_phone",                   # 22
    "linkedin_connected",               # 23
]

CANONICAL_COL_ORDER = ["candidate_id"] + PROFILE_COLS + LIST_COLS + SIGNAL_COLS

_FLOAT_COLS = [
    "profile_years_of_experience", "profile_completeness_score",
    "recruiter_response_rate", "avg_response_time_hours",
    "expected_salary_min", "expected_salary_max",
    "github_activity_score", "interview_completion_rate", "offer_acceptance_rate",
]

_INT_COLS = [
    "profile_views_received_30d", "applications_submitted_30d",
    "connection_count", "endorsements_received", "notice_period_days",
    "search_appearance_30d", "saved_by_recruiters_30d",
]

_BOOL_COLS = [
    "open_to_work_flag", "willing_to_relocate",
    "verified_email", "verified_phone", "linkedin_connected",
]

_DATE_COLS = ["signup_date", "last_active_date"]


def _flatten_record(record: dict) -> dict:
    """Flatten one raw JSONL dict into a single-level dict ready for a DataFrame row."""
    out: dict = {"candidate_id": record.get("candidate_id")}

    p = record.get("profile") or {}
    out["profile_anonymized_name"] = p.get("anonymized_name")
    out["profile_headline"] = p.get("headline")
    out["profile_summary"] = p.get("summary")
    out["profile_location"] = p.get("location")
    out["profile_country"] = p.get("country")
    out["profile_years_of_experience"] = p.get("years_of_experience")
    out["profile_current_title"] = p.get("current_title")
    out["profile_current_company"] = p.get("current_company")
    out["profile_current_company_size"] = p.get("current_company_size")
    out["profile_current_industry"] = p.get("current_industry")

    out["career_history"] = record.get("career_history") or []
    out["skills"] = record.get("skills") or []
    out["education"] = record.get("education") or []
    out["certifications"] = record.get("certifications") or []
    out["languages"] = record.get("languages") or []

    sig = record.get("redrob_signals") or {}
    out["profile_completeness_score"] = sig.get("profile_completeness_score")
    out["signup_date"] = sig.get("signup_date")
    out["last_active_date"] = sig.get("last_active_date")
    out["open_to_work_flag"] = sig.get("open_to_work_flag")
    out["profile_views_received_30d"] = sig.get("profile_views_received_30d")
    out["applications_submitted_30d"] = sig.get("applications_submitted_30d")
    out["recruiter_response_rate"] = sig.get("recruiter_response_rate")
    out["avg_response_time_hours"] = sig.get("avg_response_time_hours")
    out["skill_assessment_scores"] = sig.get("skill_assessment_scores") or {}
    out["connection_count"] = sig.get("connection_count")
    out["endorsements_received"] = sig.get("endorsements_received")
    out["notice_period_days"] = sig.get("notice_period_days")

    salary = sig.get("expected_salary_range_inr_lpa") or {}
    out["expected_salary_min"] = salary.get("min")
    out["expected_salary_max"] = salary.get("max")

    out["preferred_work_mode"] = sig.get("preferred_work_mode")
    out["willing_to_relocate"] = sig.get("willing_to_relocate")
    out["github_activity_score"] = sig.get("github_activity_score")
    out["search_appearance_30d"] = sig.get("search_appearance_30d")
    out["saved_by_recruiters_30d"] = sig.get("saved_by_recruiters_30d")
    out["interview_completion_rate"] = sig.get("interview_completion_rate")
    out["offer_acceptance_rate"] = sig.get("offer_acceptance_rate")
    out["verified_email"] = sig.get("verified_email")
    out["verified_phone"] = sig.get("verified_phone")
    out["linkedin_connected"] = sig.get("linkedin_connected")

    return out


def _iter_records(path: Path) -> Iterator[dict]:
    """Yield parsed dicts from a .jsonl or .jsonl.gz file, skipping blank lines."""
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as fh:
        for raw_line in fh:
            line = raw_line.strip()
            if line:
                yield json.loads(line)


def load_candidates(data_path: PathLike) -> pd.DataFrame:
    """
    Load a raw candidates .jsonl / .jsonl.gz file into a typed, flat DataFrame.

    This is the single entry point rank.py should call as stage 0 of the
    pipeline. Everything downstream (gate1, gate2, scoring layers) operates
    on the DataFrame this returns — nothing is written to disk here.
    """
    path = Path(data_path)
    if not path.exists():
        raise FileNotFoundError(f"Candidate file not found: {path}")

    records = [_flatten_record(r) for r in _iter_records(path)]
    if not records:
        raise ValueError(f"No records found in {path}")

    df = pd.DataFrame(records)

    extra_cols = [c for c in df.columns if c not in CANONICAL_COL_ORDER]
    df = df[CANONICAL_COL_ORDER + extra_cols]

    for col in _DATE_COLS:
        df[col] = pd.to_datetime(df[col], errors="coerce")

    for col in _BOOL_COLS:
        df[col] = df[col].astype("boolean")

    for col in _FLOAT_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce").astype("float32")

    for col in _INT_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce").astype("Int32")

    return df


if __name__ == "__main__":
    import sys

    if len(sys.argv) != 2:
        print("Usage: python data_loader.py <path-to-candidates.jsonl[.gz]>")
        sys.exit(1)

    df = load_candidates(sys.argv[1])
    print(f"Loaded {len(df):,} candidates, {df.shape[1]} columns")
    print(df[["candidate_id", "profile_current_title", "profile_current_industry"]].head(10))