"""Gate 1 runtime stage: title/role verdict (gate1_title) + tier/evidence enrichment (gate1_filter).

Wraps the notebook "apply" cells so rank.py can run Gate 1 on an in-memory
DataFrame instead of reading/writing pickles. Logic is unchanged.
"""
import pandas as pd

from gate1_filter import (classify_industry_tier, classify_title_tier,
                          scan_career_history, scan_profile_text)
from gate1_title import gate1_verdict


def run_gate1(df: pd.DataFrame, enrich: bool = True) -> pd.DataFrame:
    """Adds gate1_verdict / gate1_reason / gate1_passed (+ tier features for survivors)."""
    df = df.copy()

    # gate1_title.ipynb, cell 9
    audit = pd.DataFrame([
        gate1_verdict(row.profile_current_title, row.profile_current_industry,
                      row.career_history, row.profile_summary)
        for row in df.itertuples()
    ])
    df["gate1_verdict"] = audit["verdict"].values
    df["gate1_reason"] = audit["reason"].values
    df["gate1_evidence_checked"] = audit["evidence_checked"].values
    df["gate1_ownership_excerpt"] = audit["ownership_excerpt"].values
    df["gate1_passed"] = df["gate1_verdict"].isin({"PASS", "BORDERLINE"})

    if not enrich or not df["gate1_passed"].any():
        return df

    # gate1_filter.ipynb, cell 8 (runs on Gate 1 survivors only)
    s = df[df["gate1_passed"]].copy()
    s["title_tier"] = s["profile_current_title"].apply(classify_title_tier)
    s["industry_tier"] = s["profile_current_industry"].apply(classify_industry_tier)
    s["career_history_evidence"] = s["career_history"].apply(scan_career_history)
    prof = pd.DataFrame(
        list(s.apply(lambda r: scan_profile_text(r["profile_summary"], r["profile_headline"]), axis=1)),
        index=s.index,
    )
    s["profile_has_ownership"] = prof["has_ownership"]
    s["profile_ownership_excerpt"] = prof["ownership_excerpt"]
    s["profile_has_adjacency"] = prof["has_adjacency"]
    s["profile_has_consumer"] = prof["has_consumer"]
    s["profile_consumer_excerpt"] = prof["consumer_excerpt"]
    s["profile_has_stuffer"] = prof["has_stuffer"]
    s["profile_stuffer_excerpt"] = prof["stuffer_excerpt"]
    s["any_ownership_evidence"] = (
        s["career_history_evidence"].apply(lambda evs: any(e["has_ownership"] for e in evs))
        | s["profile_has_ownership"]
    )
    s["any_consumer_only_no_ownership"] = (
        (s["career_history_evidence"].apply(lambda evs: any(e["has_consumer"] for e in evs))
         | s["profile_has_consumer"])
        & ~s["any_ownership_evidence"]
    )
    new_cols = [c for c in s.columns if c not in df.columns]
    return df.join(s[new_cols])
