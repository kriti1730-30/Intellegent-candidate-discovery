"""Scoring Layer 1 (ML depth score from governing-verb tiers) -- library cells of scoring_layer1.ipynb, verbatim."""
import re

import pandas as pd
from constants import (
    OWNERSHIP_VERB_ALT, PARTICIPATION_VERB_ALT, ADJACENCY_PHRASE_MARKERS,
    EMBEDDING_RETRIEVAL_ARTIFACT_ALT, VECTOR_DB_ARTIFACT_ALT,
    EVAL_FRAMEWORK_ARTIFACT_ALT, RANKING_SHIPPED_ARTIFACT_ALT,
    PYTHON_EVIDENCE_TOKEN_ALT, SPECIFICITY_MARKER_PATTERNS,
    RATIONALE_MARKER_PATTERNS, STUFFER_LANGUAGE_PATTERNS,
)


# ---- scoring_layer1.ipynb cell [1] ----
_STUFFER_RE_LIST = [re.compile(p, re.IGNORECASE) for p in STUFFER_LANGUAGE_PATTERNS]

# Supplemental local disclaimer phrases not yet in STUFFER_LANGUAGE_PATTERNS —
# explicit "not professional" disclaimers that co-occur with the false-
# positive pattern in this dataset's synthetic self-learner template.
DISCLAIMER_GUARD_PATTERNS = [
    r"haven.?t\s+done\s+it\s+in\s+a\s+professional\s+capacity",
    r"not\s+(?:done|used)\s+(?:this\s+)?professionally",
    r"outside\s+of\s+work",
    r"in\s+my\s+(?:spare|free)\s+time",
    r"on\s+the\s+side",
]
_DISCLAIMER_RE_LIST = _STUFFER_RE_LIST + [re.compile(p, re.IGNORECASE) for p in DISCLAIMER_GUARD_PATTERNS]


# ---- scoring_layer1.ipynb cell [2] ----
_OWNERSHIP_VERB_RE = re.compile(OWNERSHIP_VERB_ALT, re.IGNORECASE)
_PARTICIPATION_VERB_RE = re.compile(PARTICIPATION_VERB_ALT, re.IGNORECASE)
_ADJACENCY_RE_LIST = [re.compile(p, re.IGNORECASE) for p in ADJACENCY_PHRASE_MARKERS]
_SPECIFICITY_RE_LIST = [re.compile(p, re.IGNORECASE) for p in SPECIFICITY_MARKER_PATTERNS]
_RATIONALE_RE_LIST = [re.compile(p, re.IGNORECASE) for p in RATIONALE_MARKER_PATTERNS]


# ---- scoring_layer1.ipynb cell [3] ----
CORE_SIGNALS = {
    "embedding_retrieval": re.compile(EMBEDDING_RETRIEVAL_ARTIFACT_ALT, re.IGNORECASE),
    "vector_db":           re.compile(VECTOR_DB_ARTIFACT_ALT, re.IGNORECASE),
    "eval_framework":      re.compile(EVAL_FRAMEWORK_ARTIFACT_ALT, re.IGNORECASE),
    "ranking_shipped":     re.compile(RANKING_SHIPPED_ARTIFACT_ALT, re.IGNORECASE),
    "python_evidence":     re.compile(PYTHON_EVIDENCE_TOKEN_ALT, re.IGNORECASE),
}

PROXIMITY_CHARS = 60  # ~ 8-10 words either side of the artifact match

TIER_CREDIT = {
    "ownership": 1.0,
    "participation": 0.5,
    "adjacency": 0.2,
    "mention_only": 0.1,
    "absent": 0.0,
}


# ---- scoring_layer1.ipynb cell [4] ----
def _closest_span_distance(target_start, target_end, spans):
    """Min char distance from [target_start,target_end) to any span in spans."""
    best = None
    for s, e in spans:
        if e <= target_start:
            d = target_start - e
        elif s >= target_end:
            d = s - target_end
        else:
            d = 0  # overlapping
        if best is None or d < best:
            best = d
    return best
def _overlaps_any(span: tuple[int, int], spans: list[tuple[int, int]]) -> bool:
    """True if span overlaps any span in spans."""
    s, e = span
    return any(not (e <= ps or s >= pe) for ps, pe in spans)


# ---- scoring_layer1.ipynb cell [5] ----
def classify_signal_tier(text: str, artifact_pattern) -> dict:
    """
    For a single core signal, find the BEST (highest-credit) governing-verb
    tier across all occurrences of the artifact in text.

    Tiers, in descending credit:
      ownership     (1.0) - built/trained/shipped/owned/... within PROXIMITY_CHARS
      participation (0.5) - contributed to/helped build/... within PROXIMITY_CHARS
      adjacency     (0.2) - familiar with/exposure to/worked with the X team/...
      mention_only  (0.1) - artifact appears in text but no governing verb nearby
      absent        (0.0) - artifact never appears
    """
    if not text:
        return {"tier": "absent", "credit": 0.0, "excerpt": None}

    artifact_matches = list(artifact_pattern.finditer(text))
    if not artifact_matches:
        return {"tier": "absent", "credit": 0.0, "excerpt": None}

    participation_spans = [m.span() for m in _PARTICIPATION_VERB_RE.finditer(text)]
    # Exclude ownership-verb hits that are actually embedded inside a
    # participation phrase ("build" inside "helped build", "developed"
    # inside "co-developed") -- the governing verb there is the phrase,
    # not the bare verb, so it must not get full ownership credit.
    ownership_spans = [
        sp for sp in (m.span() for m in _OWNERSHIP_VERB_RE.finditer(text))
        if not _overlaps_any(sp, participation_spans)
    ]
    adjacency_spans = []
    for pat in _ADJACENCY_RE_LIST:
        adjacency_spans.extend(m.span() for m in pat.finditer(text))

    best_tier = "mention_only"
    best_excerpt = text[artifact_matches[0].start():artifact_matches[0].end()]

    for am in artifact_matches:
        a_start, a_end = am.span()

        d_own = _closest_span_distance(a_start, a_end, ownership_spans) if ownership_spans else None
        d_part = _closest_span_distance(a_start, a_end, participation_spans) if participation_spans else None
        d_adj = _closest_span_distance(a_start, a_end, adjacency_spans) if adjacency_spans else None

        if d_own is not None and d_own <= PROXIMITY_CHARS:
            return {"tier": "ownership", "credit": 1.0,
                    "excerpt": text[max(0, a_start - 30):a_end + 30].strip()}
        if d_part is not None and d_part <= PROXIMITY_CHARS and best_tier not in ("ownership",):
            best_tier = "participation"
            best_excerpt = text[max(0, a_start - 30):a_end + 30].strip()
        if d_adj is not None and d_adj <= PROXIMITY_CHARS and best_tier == "mention_only":
            best_tier = "adjacency"
            best_excerpt = text[max(0, a_start - 30):a_end + 30].strip()

    return {"tier": best_tier, "credit": TIER_CREDIT[best_tier], "excerpt": best_excerpt}


# ---- scoring_layer1.ipynb cell [6] ----
def _dedup_text(career_history: list, dup_pairs: list) -> str:
    """Concatenate descriptions, keeping only ONE description per duplicate
    cluster (per Gate 2 CHECK 1 semantics: 'signal counted once only')."""
    dup_positions = set()
    for a, b in (dup_pairs or []):
        dup_positions.add(b)  # keep the first index of each pair, drop the second

    parts = []
    for i, entry in enumerate(career_history):
        if i in dup_positions:
            continue
        desc = (entry.get("description") or "").strip()
        if desc:
            parts.append(desc)
    return " ".join(parts)


# ---- scoring_layer1.ipynb cell [7] ----
RELIABILITY_MULTIPLIER = {"full": 1.0, "partial": 0.85, "none": 0.6}


def compute_ml_depth_score(row) -> dict:
    text = _dedup_text(row.career_history, row.dup_pairs) + " " + (row.profile_summary or "")

    signal_results = {name: classify_signal_tier(text, pat) for name, pat in CORE_SIGNALS.items()}
    raw_score = sum(r["credit"] for r in signal_results.values()) / len(CORE_SIGNALS)

    has_metric_or_failure = any(p.search(text) for p in _SPECIFICITY_RE_LIST)
    has_rationale = any(p.search(text) for p in _RATIONALE_RE_LIST)
    specificity_bonus = (0.10 if has_metric_or_failure else 0.0) + (0.10 if has_rationale else 0.0)

    pre_reliability = min(1.0, raw_score + specificity_bonus)
    reliability_mult = RELIABILITY_MULTIPLIER.get(row.dup_reliability, 1.0)
    final_score = round(pre_reliability * reliability_mult, 4)

    return {
        "ml_depth_score": final_score,
        "ml_depth_raw_score": round(raw_score, 4),
        "ml_depth_specificity_bonus": specificity_bonus,
        "ml_depth_reliability_mult": reliability_mult,
        **{f"signal_{k}_tier": v["tier"] for k, v in signal_results.items()},
        **{f"signal_{k}_excerpt": v["excerpt"] for k, v in signal_results.items()},
    }


# ---- runtime wrapper (scoring_layer1.ipynb cell 8, operating on a DataFrame) ----
def apply_ml_depth_scoring(df: pd.DataFrame) -> pd.DataFrame:
    """Adds ml_depth_score and the per-signal tier/excerpt columns."""
    df = df.copy()
    score_df = pd.DataFrame([compute_ml_depth_score(row) for row in df.itertuples()])
    for col in score_df.columns:
        df[col] = score_df[col].values
    return df
