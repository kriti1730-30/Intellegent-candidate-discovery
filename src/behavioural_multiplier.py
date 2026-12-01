
# ---- behavioural_multiplier.ipynb cell [0] ----
"""
behavioral_multiplier.py

BEHAVIORAL MULTIPLIER: "Will we actually be able to hire this person?"
Applied LAST, separate from ML quality.

IMPORTANT DEVIATION FROM THE ORIGINAL ARCHITECTURE DIAGRAM, INTENTIONAL:
github_activity_score is EXCLUDED from this layer. The original diagram
lists it here, but that's the pre-correction version -- your own
architecture correction moved it to a dedicated scoring layer
(github_layer.py) applied right after Scoring Layer 1. Leaving it in
both places would double-count the same signal. This file only reads it
if that bonus wasn't already added upstream (it will have been, by the
time this layer runs) -- so it's correctly absent here.

last_active_date sets the BASE multiplier (1.2 / 1.0 / 0.8 / 0.5).
Every other signal is an additive delta on top of that base, then the
whole thing is clipped to the stated hard range [0.4, 1.3].
"""


# ---- behavioural_multiplier.ipynb cell [1] ----
from datetime import datetime, timezone

import pandas as pd

# Reference date for recency (None = today, as in the notebook). rank.py --as-of sets it.
AS_OF = None

# ── last_active_date -> base multiplier ─────────────────────────────────
def _last_active_base(last_active_date) -> float:
    if pd.isna(last_active_date):
        return 0.8   # unknown -- treat as the 90-180 day tier, not a hard floor
    if AS_OF is not None:  # packaging addition: fixed reference date for reproducible runs
        now = pd.Timestamp(AS_OF).tz_localize(last_active_date.tzinfo) if last_active_date.tzinfo else pd.Timestamp(AS_OF)
    else:
        now = pd.Timestamp.now(tz=last_active_date.tzinfo) if last_active_date.tzinfo else pd.Timestamp.now()
    days = (now - last_active_date).days
    if days <= 30:
        return 1.2
    if days <= 90:
        return 1.0
    if days <= 180:
        return 0.8
    return 0.5


# ---- behavioural_multiplier.ipynb cell [2] ----
def _recruiter_response_delta(rate) -> float:
    if pd.isna(rate):
        return 0.0
    if rate > 0.7:
        return 0.15
    if rate >= 0.4:
        return 0.0
    if rate >= 0.1:
        return -0.05
    return -0.15


# ---- behavioural_multiplier.ipynb cell [3] ----
def _avg_response_time_delta(hours) -> float:
    if pd.isna(hours):
        return 0.0
    if hours < 24:
        return 0.05
    if hours <= 72:
        return 0.0
    if hours > 168:
        return -0.05
    return 0.0   # 72-168h: mild zone, no explicit tier given -- neutral


# ---- behavioural_multiplier.ipynb cell [4] ----
def _interview_completion_delta(rate) -> float:
    if pd.isna(rate):
        return 0.0
    if rate > 0.8:
        return 0.05
    if rate < 0.3:
        return -0.10
    return 0.0


# ---- behavioural_multiplier.ipynb cell [5] ----
def _saved_by_recruiters_delta(count, threshold: int = 5) -> float:
    if pd.isna(count):
        return 0.0
    return 0.03 if count >= threshold else 0.0


# ---- behavioural_multiplier.ipynb cell [6] ----
def _offer_acceptance_delta(rate) -> float:
    if pd.isna(rate) or rate == -1:
        return 0.0   # no offer history -- neutral, per spec
    if rate > 0.5:
        return 0.05
    if rate < 0.2:
        return -0.03
    return 0.0


# ---- behavioural_multiplier.ipynb cell [7] ----
def compute_behavioral_multiplier(row) -> dict:
    base = _last_active_base(row.last_active_date)

    delta = 0.0
    delta += _recruiter_response_delta(row.recruiter_response_rate)
    delta += 0.1 if bool(row.open_to_work_flag) else 0.0
    delta += _avg_response_time_delta(row.avg_response_time_hours)
    delta += _interview_completion_delta(row.interview_completion_rate)
    delta += _saved_by_recruiters_delta(row.saved_by_recruiters_30d)
    delta += _offer_acceptance_delta(row.offer_acceptance_rate)

    final_mult = max(0.4, min(1.3, base + delta))

    return {
        "behavioral_base": round(base, 4),
        "behavioral_delta": round(delta, 4),
        "behavioral_multiplier": round(final_mult, 4),
    }


# ---- behavioural_multiplier.ipynb cell [8] ----
def apply_behavioral_multiplier(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    records = [compute_behavioral_multiplier(row) for row in df.itertuples()]
    rec_df = pd.DataFrame(records)
    for col in rec_df.columns:
        df[col] = rec_df[col].values
    return df
