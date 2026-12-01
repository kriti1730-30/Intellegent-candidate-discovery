"""
pipeline/scoring_layer3_runtime.py

RUNTIME counterpart to scoring_layer3_precompute.ipynb -- this is the
"scoring_layer3.py" that scoring_layer3_precompute.ipynb's own docstring
already refers to ("rank.py's runtime layer (scoring_layer3.py) reads
this cache and never invokes the model itself unless it hits a
candidate_id that isn't cached"). Called from rank.py during the actual
ranking step, which must fit the 5-minute CPU budget with zero network.

Two paths, same output shape (adds a `cross_encoder_score` column, 0-1):

  1. FULL-POOL run (Stage 3 reproduction): candidate_id is in the
     precomputed cache (artifacts/scoring_layer3_cache.pkl, built ahead
     of time offline on the known top-500 shortlist via
     scoring_layer3_precompute.ipynb) -> a dict lookup, effectively free.
     This is what keeps the full 100K run inside the 5-minute budget.

  2. SANDBOX run (submission_spec.md Section 10.5: an arbitrary sample of
     <=100 candidates): candidate_ids are unknown to the cache -> live CPU
     inference via the cross-encoder loaded from model_cache.py's
     offline-baked cache. Only ever a few dozen candidates take this path
     (the shortlist itself is capped at 500 in rank.py, and a Section
     10.5 sandbox sample is <=100 total), so it comfortably fits the CPU
     time budget even without a GPU.
"""
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from pipeline.model_cache import get_cross_encoder

MAX_ROLES_IN_TEXT = 3  # must match scoring_layer3_precompute.ipynb's cap

# Fallback query used only if the cache file doesn't carry its own `query`
# field (e.g. a from-scratch sandbox run with no precompute cache at all).
# Keep this in sync with CROSS_ENCODER_QUERY in scoring_layer3_precompute.ipynb --
# whichever query the cache was built with always takes precedence (see
# load_cache_payload below), this is only the last-resort default.
DEFAULT_CROSS_ENCODER_QUERY = (
    "Senior applied ML engineer with production experience owning "
    "embedding-based retrieval and ranking systems, having handled "
    "embedding drift, index refresh, designed evaluation frameworks for "
    "search quality, at product companies with real user traffic, not API "
    "wrappers or research only"
)


def _dedup_role_indices(career_history: list, dup_pairs: list) -> list:
    drop = {b for a, b in (dup_pairs or [])}
    return [i for i in range(len(career_history)) if i not in drop]


def _recency_order(career_history: list, keep: list) -> list:
    current = [i for i in keep if career_history[i].get("is_current")]
    other = sorted(
        [i for i in keep if not career_history[i].get("is_current")],
        key=lambda i: career_history[i].get("start_date") or "0000-00-00",
        reverse=True,
    )
    return current + other


def build_candidate_text(career_history: list, dup_pairs: list, summary: str) -> str:
    """Identical semantics to scoring_layer3_precompute.ipynb's
    build_candidate_text -- kept in sync so cached and live-fallback
    scores are comparable."""
    keep = _dedup_role_indices(career_history, dup_pairs)
    ordered = _recency_order(career_history, keep)[:MAX_ROLES_IN_TEXT]
    parts = [
        (career_history[i].get("description") or "").strip()
        for i in ordered
        if (career_history[i].get("description") or "").strip()
    ]
    text = " ".join(parts)
    if summary:
        text = f"{text} {summary.strip()}"
    return text.strip()


def load_cache_payload(cache_path: Path) -> dict:
    """Returns {'query': ..., 'model_name': ..., 'scores': {candidate_id: score}}.
    Missing file -> empty payload (every candidate takes the live path;
    this is the expected, correct behavior for a from-scratch sandbox run
    with no precompute step)."""
    if not cache_path.exists():
        return {"query": DEFAULT_CROSS_ENCODER_QUERY, "model_name": None, "scores": {}}
    with open(cache_path, "rb") as f:
        payload = pickle.load(f)
    payload.setdefault("query", DEFAULT_CROSS_ENCODER_QUERY)
    payload.setdefault("scores", {})
    return payload


def score_cross_encoder(df: pd.DataFrame, cache_path: Path) -> pd.DataFrame:
    """Adds 'cross_encoder_score' (0-1) to a copy of df. Cache hits are
    free; misses trigger a single batched live CPU inference call
    covering only the miss rows."""
    df = df.copy()
    payload = load_cache_payload(cache_path)
    cache = payload["scores"]
    query = payload["query"]

    cached_scores = df["candidate_id"].map(cache)
    miss_mask = cached_scores.isna()
    df["cross_encoder_score"] = cached_scores.astype(float)

    n_miss = int(miss_mask.sum())
    if n_miss > 0:
        print(
            f"[scoring_layer3_runtime] {n_miss}/{len(df)} candidate(s) not in "
            f"the precomputed cache -- running live CPU cross-encoder "
            f"inference (expected for the Section 10.5 sandbox / any "
            f"candidate_id outside the known pool)."
        )
        model = get_cross_encoder()
        miss_rows = df.loc[miss_mask]
        texts = [
            build_candidate_text(r.career_history, r.dup_pairs, r.profile_summary)
            for r in miss_rows.itertuples()
        ]
        pairs = [(query, t) for t in texts]
        raw_scores = model.predict(pairs, show_progress_bar=False)
        live_scores = 1.0 / (1.0 + np.exp(-np.asarray(raw_scores)))
        df.loc[miss_mask, "cross_encoder_score"] = live_scores

    return df
