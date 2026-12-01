"""Gate 2 (structural, authenticity and ML-production checks) -- library cells of gate2.ipynb, verbatim."""
import re
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from constants import (
    CONSULTING_FIRM_NAMES,
    RESEARCH_INDUSTRIES,
    RESEARCH_LANGUAGE_PATTERNS,
    DEPLOYMENT_LANGUAGE_PATTERNS,
    SPECIFICITY_MARKER_PATTERNS,
    ML_DOMAIN_KEYWORDS,
    CONSUMER_TOOL_PATTERNS,
    STUFFER_LANGUAGE_PATTERNS,
    OWNERSHIP_VERB_ALT,
    ML_ARTIFACT_ALT,
    OWNERSHIP_EVIDENCE_WORD_GAP,
    ADJACENCY_PHRASE_MARKERS,
)


# ---- gate2.ipynb cell [1] ----
# Duplicate description threshold: cosine sim ≥ this → roles are near-identical
DUPLICATE_SIM_THRESHOLD = 0.92

# Senior non-coder: only runs for candidates with YOE ≥ this
SENIOR_YOE_THRESHOLD = 6

# Consulting industry label that appears directly in career_history.industry
# (in addition to firm-name matching from constants.py)
CONSULTING_INDUSTRY_LABELS = {"it services", "consulting"}


# ---- gate2.ipynb cell [2] ----
# ---- disclaimer guard (the fix) ----
# Same list Scoring Layer 1 uses locally, kept local here too (constants.py untouched).
DISCLAIMER_GUARD_PATTERNS = [
    r"haven.?t\s+done\s+it\s+in\s+a\s+professional\s+capacity",
    r"not\s+(?:done|used)\s+(?:this\s+)?professionally",
    r"outside\s+of\s+work",
    r"in\s+my\s+(?:spare|free)\s+time",
    r"on\s+the\s+side",
]
_GUARD_WINDOW_CHARS = 120  # chars either side of an ownership match to scan for a disclaimer


# ---- gate2.ipynb cell [3] ----
# Signal A for senior non-coder check:
# Titles that suggest the person is managing engineers rather than coding.
# Deliberately conservative list — only clear-cut management/arch-only roles.
NON_CODER_TITLE_PATTERNS = {
    "tech lead",
    "technical lead",
    "engineering manager",
    "engineering lead",
    "vp engineering",
    "vp of engineering",
    "director of engineering",
    "head of engineering",
    "chief technology officer",
    "cto",
    "principal architect",
    "enterprise architect",
    "chief architect",
    # Note: "solutions architect" excluded — they often still write code.
    # "staff engineer" excluded — usually still writes code at top companies.
}

# Signal B for senior non-coder check:
# Language that describes managing people/direction rather than writing code.
DELEGATION_LANGUAGE_PATTERNS = [
    r"led\s+(?:a\s+)?team\s+of\s+\d+",
    r"managed\s+(?:a\s+)?team\s+of\s+\d+",
    r"managed?\s+\d+\s+engineer",
    r"led\s+the\s+team\s+that\s+(?:built|developed|shipped|created)",
    r"managed\s+engineers?\s+who\s+(?:built|developed|shipped)",
    r"oversaw\s+the\s+development\s+of",
    r"without\s+(?:writing|coding|implementing)\s+(?:any\s+)?code",
    r"moved?\s+(?:into|to)\s+(?:pure\s+)?(?:architecture|tech\s+lead|management)",
    r"transitioned?\s+(?:into|to)\s+(?:management|leadership|architect)",
    r"haven.{0,3}t\s+written\s+(?:production\s+)?code",
    r"focus(?:ed|ing)?\s+on\s+mentoring\s+rather\s+than\s+coding",
]


# ---- gate2.ipynb cell [4] ----
_RESEARCH_RE   = [re.compile(p, re.IGNORECASE) for p in RESEARCH_LANGUAGE_PATTERNS]
_DEPLOY_RE     = [re.compile(p, re.IGNORECASE) for p in DEPLOYMENT_LANGUAGE_PATTERNS]
_SPECIFIC_RE   = [re.compile(p, re.IGNORECASE) for p in SPECIFICITY_MARKER_PATTERNS]
_ML_RE         = [re.compile(p, re.IGNORECASE) for p in ML_DOMAIN_KEYWORDS]
_CONSUMER_RE   = [re.compile(p, re.IGNORECASE) for p in CONSUMER_TOOL_PATTERNS]
_STUFFER_RE    = [re.compile(p, re.IGNORECASE) for p in STUFFER_LANGUAGE_PATTERNS]
_ADJACENCY_RE  = [re.compile(p, re.IGNORECASE) for p in ADJACENCY_PHRASE_MARKERS]
_DELEGATE_RE   = [re.compile(p, re.IGNORECASE) for p in DELEGATION_LANGUAGE_PATTERNS]
_GUARD_RE     = _STUFFER_RE + [re.compile(p, re.IGNORECASE) for p in DISCLAIMER_GUARD_PATTERNS]
# Bounded ownership pattern (imported from constants; compiling here for Gate 2 use)
_OWNERSHIP_RE = re.compile(
    rf"\b{OWNERSHIP_VERB_ALT}\b{OWNERSHIP_EVIDENCE_WORD_GAP}\s+\b{ML_ARTIFACT_ALT}\b"
    rf"|\b{ML_ARTIFACT_ALT}\b{OWNERSHIP_EVIDENCE_WORD_GAP}\s+\b{OWNERSHIP_VERB_ALT}\b",
    re.IGNORECASE,
)

# Self-test: the bounded pattern must NOT fire on the content-writer false-positive
_FP_TEXT = (
    "Content writing and SEO strategy. Wrote articles on AI/ML topics that ranked "
    "well. Recent work has been on AI-assisted content production using LLM tools."
)
assert _OWNERSHIP_RE.search(_FP_TEXT) is None, "Ownership pattern should not fire on this text"

_DISCLAIMER_TEXT = ("I've been keeping up with AI/ML at a self-learner level — taken some "
                     "online courses, played with the OpenAI and Anthropic APIs, built a small "
                     "RAG side project — but I haven't done it in a professional capacity yet.")
assert _OWNERSHIP_RE.search(_DISCLAIMER_TEXT) is not None, "raw pattern should still match (that's the bug)"


# ---- gate2.ipynb cell [5] ----
def _guarded_ownership_search(text: str) -> tuple[bool, Optional[str]]:
    """
    Ownership search with disclaimer guard.
    Finds ALL ownership matches, discards any whose surrounding window contains
    a disclaimer/stuffer phrase, returns the first surviving match.
    """
    if not text:
        return False, None
    for m in _OWNERSHIP_RE.finditer(text):
        start, end = m.span()
        window = text[max(0, start - _GUARD_WINDOW_CHARS): end + _GUARD_WINDOW_CHARS]
        if any(p.search(window) for p in _GUARD_RE):
            continue  # disclaimed — do not credit
        return True, m.group(0)
    return False, None

assert _guarded_ownership_search(_DISCLAIMER_TEXT)[0] is False, "guard should suppress the disclaimed match"

_GENUINE_TEXT = ("Owned the ranking layer for an e-commerce search product, evolving it from a "
                  "hand-tuned scoring function to a learning-to-rank model over 9 months.")
assert _guarded_ownership_search(_GENUINE_TEXT)[0] is True, "guard must not suppress genuine ownership"


# ---- gate2.ipynb cell [7] ----
def _first_match(text: str, compiled_patterns: list) -> tuple[bool, Optional[str]]:
    """Return (matched: bool, excerpt: str | None) for a list of compiled patterns."""
    if not text:
        return False, None
    for pat in compiled_patterns:
        m = pat.search(text)
        if m:
            return True, m.group(0)
    return False, None


def _count_hits(text: str, compiled_patterns: list) -> int:
    """Count how many distinct compiled patterns match the text."""
    if not text:
        return 0
    return sum(1 for pat in compiled_patterns if pat.search(text))


def _all_descriptions(career_history: list) -> str:
    """Concatenate all non-empty role descriptions into one string."""
    return " ".join(
        (entry.get("description") or "").strip()
        for entry in career_history
        if (entry.get("description") or "").strip()
    )


def _normalise_company(name: str) -> str:
    """Lowercase + strip punctuation for firm name matching."""
    return re.sub(r"[^a-z0-9 ]", "", (name or "").lower().strip())


def _notice_flag(days) -> str:
    """Human-readable notice period category (metadata only, no score impact)."""
    if days is None or pd.isna(days):
        return "unknown"
    days = int(days)
    if days <= 30:
        return "immediate (≤30 days)"
    if days <= 60:
        return "short (31–60 days)"
    if days <= 90:
        return "standard (61–90 days)"
    return "long (>90 days) — flag for recruiter"


# ---- gate2.ipynb cell [8] ----
def _role_is_consulting(entry: dict) -> bool:
    """
    True if a single career history entry is at a consulting firm.
    Two signals: firm name OR industry label.
    """
    company_norm = _normalise_company(entry.get("company", ""))
    industry_norm = (entry.get("industry") or "").lower().strip()

    # Firm-name match (partial — 'tcs' inside 'tcs ltd' still hits)
    if any(firm in company_norm for firm in CONSULTING_FIRM_NAMES):
        return True

    # Industry label match
    if industry_norm in CONSULTING_INDUSTRY_LABELS:
        return True

    return False


# ---- gate2.ipynb cell [9] ----
def _role_is_research(entry: dict) -> bool:
    """
    True if a single career history entry is primarily a research/academic role.
    Uses both industry field (rarely set in this dataset) and description text.
    """
    industry_norm = (entry.get("industry") or "").lower().strip()

    # Industry field (rarely populated in this dataset but check anyway)
    if any(r in industry_norm for r in RESEARCH_INDUSTRIES):
        return True

    # Description must have ≥2 distinct research patterns to avoid false positives
    desc = (entry.get("description") or "").strip()
    if _count_hits(desc, _RESEARCH_RE) >= 2:
        return True

    return False


def _compute_career_months(career_history: list) -> dict:
    """Returns total months in each context category."""
    months = {"consulting": 0, "research": 0, "product": 0, "total": 0}
    for entry in career_history:
        m = entry.get("duration_months") or 0
        if _role_is_consulting(entry):
            months["consulting"] += m
        elif _role_is_research(entry):
            months["research"] += m
        else:
            months["product"] += m
        months["total"] += m
    return months


def check_consulting(career_history: list, all_desc_text: str) -> dict:
    """
    Disqualify if:
    - consulting months ≥ 80% of total career  →  no product experience at all
    - consulting months > product months AND no ML ownership evidence anywhere

    Pass if product months ≥ consulting months (prior product experience wins).
    """
    bk    = _compute_career_months(career_history)
    total = max(bk["total"], 1)
    c_mo  = bk["consulting"]
    p_mo  = bk["product"]
    ratio = c_mo / total

    has_ml_ownership = bool(_OWNERSHIP_RE.search(all_desc_text))

    if ratio >= 0.80:
        return dict(
            verdict="DISQUALIFY",
            reason=f"consulting career ≥80% of total ({c_mo}/{total} months)",
            consulting_months=c_mo, product_months=p_mo, consulting_ratio=round(ratio, 2),
        )

    if c_mo > p_mo and not has_ml_ownership:
        return dict(
            verdict="DISQUALIFY",
            reason=(
                f"consulting ({c_mo} mo) > product ({p_mo} mo) "
                "with no ML ownership evidence in any description"
            ),
            consulting_months=c_mo, product_months=p_mo, consulting_ratio=round(ratio, 2),
        )

    return dict(
        verdict="PASS",
        reason=(
            f"product ({p_mo} mo) ≥ consulting ({c_mo} mo)"
            if p_mo >= c_mo
            else "consulting > product but ML ownership evidence found"
        ),
        consulting_months=c_mo, product_months=p_mo, consulting_ratio=round(ratio, 2),
    )


# ---- gate2.ipynb cell [10] ----
def check_research(career_history: list, all_desc_text: str) -> dict:
    """
    Disqualify only if:
    - research months > product months
    - AND zero deployment language anywhere in any description

    If they have some production experience (product months ≥ research months), pass.
    If research > product but they have deployment language, pass with research_ratio
    preserved for the Scoring Layer penalty.
    """
    bk    = _compute_career_months(career_history)
    total = max(bk["total"], 1)
    r_mo  = bk["research"]
    p_mo  = bk["product"]

    has_deployment, _ = _first_match(all_desc_text, _DEPLOY_RE)

    if r_mo > p_mo and not has_deployment:
        return dict(
            verdict="DISQUALIFY",
            reason=(
                f"research ({r_mo} mo) > product ({p_mo} mo); "
                "zero deployment language found in any description"
            ),
            research_months=r_mo, product_months=p_mo,
            research_ratio=round(r_mo / total, 2),
        )

    return dict(
        verdict="PASS",
        reason=(
            f"product ({p_mo} mo) ≥ research ({r_mo} mo)"
            if p_mo >= r_mo
            else "research > product but deployment language found"
        ),
        research_months=r_mo, product_months=p_mo,
        research_ratio=round(r_mo / total, 2),
    )


# ---- gate2.ipynb cell [11] ----
def check_senior_non_coder(
    career_history: list,
    years_of_experience: float,
    all_desc_text: str,
) -> dict:
    """
    Disqualify if the candidate is senior (YOE ≥ 6) AND shows BOTH:
    - Signal A: recent title belongs to NON_CODER_TITLE_PATTERNS
    - Signal B: career descriptions contain DELEGATION_LANGUAGE_PATTERNS

    GitHub score is NOT used here — it lives in the separate GitHub layer.
    Requiring BOTH signals prevents false positives from e.g. a tech lead
    who still writes most of the code.
    """
    yoe = years_of_experience or 0

    if yoe < SENIOR_YOE_THRESHOLD:
        return dict(
            verdict="PASS",
            reason=f"below seniority threshold ({yoe:.1f} yrs < {SENIOR_YOE_THRESHOLD})",
            non_coder_title=None,
            delegation_excerpt=None,
        )

    # Signal A — check the two most recent roles for non-coder titles
    recent_roles = sorted(
        career_history,
        key=lambda e: e.get("start_date") or "0000-00-00",
        reverse=True,
    )[:2]

    non_coder_title = None
    for entry in recent_roles:
        title_norm = (entry.get("title") or "").lower().strip()
        if any(pattern in title_norm for pattern in NON_CODER_TITLE_PATTERNS):
            non_coder_title = title_norm
            break

    # Signal B — delegation language anywhere in career text
    has_delegation, delegation_excerpt = _first_match(all_desc_text, _DELEGATE_RE)

    if non_coder_title and has_delegation:
        return dict(
            verdict="DISQUALIFY",
            reason=(
                f"senior non-coder: title='{non_coder_title}' "
                f"+ delegation language: '{delegation_excerpt[:80]}'"
            ),
            non_coder_title=non_coder_title,
            delegation_excerpt=delegation_excerpt,
        )

    return dict(
        verdict="PASS",
        reason=(
            f"senior ({yoe:.1f} yrs) but "
            + (
                "no non-coder title in recent roles"
                if not non_coder_title
                else "non-coder title present but no delegation language in descriptions"
            )
        ),
        non_coder_title=non_coder_title,
        delegation_excerpt=delegation_excerpt if has_delegation else None,
    )


# ---- gate2.ipynb cell [12] ----
# Threshold validated against the full Gate-2 PASS population: p99 gap =
# 0.20yr (rounding noise), then a hard empty gap, then the next candidate
# at 1.92yr, max 11.43yr. 1.5yr sits cleanly in the empty gap -- wide
# margin on both sides, zero legitimate candidates at risk.
YOE_GAP_DISQUALIFY_THRESHOLD = 1.5  # years


def check_yoe_consistency(career_history: list, years_of_experience: float) -> dict:
    """
    Structural honeypot check: stated profile_years_of_experience must be
    roughly consistent with the sum of career_history duration_months.

    Catches fabricated profiles where the free-text (summary, descriptions)
    was hand-crafted to look ideal but the structured fields weren't kept
    internally consistent -- exactly the honeypot cluster you found sharing
    an identical "ideal candidate" summary template. Pure arithmetic, no
    NLP, so it can't be fooled by good writing the way lexical/embedding
    checks can.
    """
    stated = years_of_experience or 0.0
    actual_months = sum((e.get("duration_months") or 0) for e in (career_history or []))
    actual_years = actual_months / 12.0
    gap = abs(stated - actual_years)

    if gap > YOE_GAP_DISQUALIFY_THRESHOLD:
        return dict(
            verdict="DISQUALIFY",
            reason=(
                f"YOE inconsistency: stated={stated:.1f}yr vs career_history "
                f"sum={actual_years:.1f}yr (gap={gap:.2f}yr > "
                f"{YOE_GAP_DISQUALIFY_THRESHOLD}yr threshold) -- likely fabricated profile"
            ),
            stated_yoe=round(stated, 2), actual_yoe=round(actual_years, 2), yoe_gap=round(gap, 2),
        )
    return dict(
        verdict="PASS",
        reason=f"YOE consistent (gap={gap:.2f}yr)",
        stated_yoe=round(stated, 2), actual_yoe=round(actual_years, 2), yoe_gap=round(gap, 2),
    )


# ---- gate2.ipynb cell [13] ----
def check_duplicate_descriptions(career_history: list) -> dict:
    """
    Detect copy-pasted role descriptions within a single candidate's career history.

    Uses TF-IDF cosine similarity (fast, no embedding model needed here).

    Design intent:
    - A candidate with 3 identical descriptions gets signal credit ONCE, not three times.
    - This doesn't penalise the candidate beyond that — maybe their role didn't change.
    - The unique_description_count is what downstream scoring uses, not total count.
    """
    indexed = [
        (i, (entry.get("description") or "").strip())
        for i, entry in enumerate(career_history)
        if (entry.get("description") or "").strip()
    ]

    if len(indexed) <= 1:
        return dict(
            duplicate_pairs=[],
            description_reliability="full",
            unique_description_count=max(len(indexed), 0),
            total_descriptions=len(indexed),
        )

    idxs  = [d[0] for d in indexed]
    texts = [d[1] for d in indexed]

    try:
        vec  = TfidfVectorizer(
            min_df=1, max_df=1.0, ngram_range=(1, 2), sublinear_tf=True
        ).fit_transform(texts)
        sims = (vec @ vec.T).toarray()
    except ValueError:
        # All descriptions exactly the same string — degenerate case
        return dict(
            duplicate_pairs=[(0, i) for i in range(1, len(texts))],
            description_reliability="none",
            unique_description_count=1,
            total_descriptions=len(texts),
        )

    dup_pairs     = []
    dup_positions = set()

    for a in range(len(texts)):
        for b in range(a + 1, len(texts)):
            if sims[a, b] >= DUPLICATE_SIM_THRESHOLD:
                dup_pairs.append((idxs[a], idxs[b]))
                dup_positions.add(a)
                dup_positions.add(b)

    # Unique count: each duplicate cluster = 1 unique signal
    unique_count = len(texts) - len(dup_positions) + (1 if dup_positions else 0)

    if not dup_pairs:
        reliability = "full"
    elif unique_count == 1:
        reliability = "none"
    else:
        reliability = "partial"

    return dict(
        duplicate_pairs=dup_pairs,
        description_reliability=reliability,
        unique_description_count=unique_count,
        total_descriptions=len(texts),
    )


# ---- gate2.ipynb cell [14] ----
def check_ml_presence(career_history: list, summary: str) -> dict:
    """
    Does ML vocabulary appear in any role description or summary?

    Lexical keyword scan using ML_DOMAIN_KEYWORDS regex patterns.
    Deliberately broad — catches anyone who has worked near ML.
    The ownership / specificity distinction is handled in Steps 4 & 5.

    Embedding-based semantic scoring is reserved for Scoring Layer 2.
    This step only gates out software engineers with ZERO ML vocabulary.

    Returns ml_presence_level: 'none' | 'weak' | 'moderate' | 'strong'
    """
    full_text = _all_descriptions(career_history) + " " + (summary or "")
    total_hits = _count_hits(full_text, _ML_RE)

    # Per-role hits for downstream recency weighting
    per_role_hits = [
        {
            "role_index": i,
            "title": entry.get("title", ""),
            "ml_keyword_hits": _count_hits(
                (entry.get("description") or "").strip(), _ML_RE
            ),
        }
        for i, entry in enumerate(career_history)
    ]

    if total_hits == 0:
        level = "none"
    elif total_hits <= 2:
        level = "weak"      # a passing mention — likely not doing ML work
    elif total_hits <= 7:
        level = "moderate"
    else:
        level = "strong"

    return dict(
        ml_presence_level=level,
        total_ml_keyword_hits=total_hits,
        per_role_ml_hits=per_role_hits,
        has_any_ml=total_hits > 0,
    )


# ---- gate2.ipynb cell [15] ----
def check_api_enthusiast(career_history: list, summary: str) -> dict:
    """
    Flag candidates whose ML language is purely tool invocation with no depth.

    API enthusiast pattern requires ALL of:
    - Consumer hits (used LangChain/OpenAI API/ChatGPT) ≥ 1
      OR stuffer hits (online courses, side projects, curious about AI) ≥ 2
    - No ownership evidence on ML artifacts (the bounded verb+artifact pattern)
    - Zero specificity markers (NDCG, embedding drift, A/B tests, etc.)

    A candidate CAN mention LangChain or OpenAI without being flagged —
    the pattern only fires when frameworks ARE the ML contribution with
    nothing underneath.
    """
    full_text = _all_descriptions(career_history) + " " + (summary or "")

    consumer_hits    = _count_hits(full_text, _CONSUMER_RE)
    stuffer_hits     = _count_hits(full_text, _STUFFER_RE)
    has_ownership    = bool(_OWNERSHIP_RE.search(full_text))
    specificity_hits = _count_hits(full_text, _SPECIFIC_RE)

    is_api_enthusiast = (
        (consumer_hits >= 1 or stuffer_hits >= 2)
        and not has_ownership
        and specificity_hits == 0
    )

    return dict(
        is_api_enthusiast=is_api_enthusiast,
        consumer_pattern_hits=consumer_hits,
        stuffer_pattern_hits=stuffer_hits,
        has_ownership_evidence=has_ownership,
        specificity_marker_hits=specificity_hits,
    )


# ---- gate2.ipynb cell [16] ----
def check_production_ml(career_history: list, summary: str) -> dict:
    """
    Positive signal extraction — how much evidence of ML shipped to real users?

    Three additive sub-signals:
    +1  Ownership verbs on ML artifacts (bounded verb+artifact pattern)
    +1  Deployment language (shipped to users, deployed to production, etc.)
    +1  Specificity markers ≥ 2 (NDCG, embedding drift, A/B tests, latency)

    Production ML score 0–3.

    Also returns per-role breakdown for the Scoring Layer to apply
    recency weighting (current role descriptions worth more than old ones).
    """
    full_text = _all_descriptions(career_history) + " " + (summary or "")

    # Overall signals
    ownership_m = _OWNERSHIP_RE.search(full_text)
    has_ownership      = ownership_m is not None
    ownership_excerpt  = ownership_m.group(0) if ownership_m else None

    has_deployment, deployment_excerpt = _first_match(full_text, _DEPLOY_RE)
    specificity_count  = _count_hits(full_text, _SPECIFIC_RE)

    prod_ml_score = (
        int(has_ownership)
        + int(has_deployment)
        + (1 if specificity_count >= 2 else 0)
    )

    # Per-role breakdown
    per_role = []
    for i, entry in enumerate(career_history):
        desc = (entry.get("description") or "").strip()
        per_role.append(dict(
            role_index=i,
            title=entry.get("title", ""),
            company=entry.get("company", ""),
            is_current=entry.get("is_current", False),
            duration_months=entry.get("duration_months", 0),
            start_date=entry.get("start_date", ""),
            has_ownership=bool(_OWNERSHIP_RE.search(desc)),
            has_deployment=bool(_first_match(desc, _DEPLOY_RE)[0]),
            specificity_hits=_count_hits(desc, _SPECIFIC_RE),
            ml_keyword_hits=_count_hits(desc, _ML_RE),
        ))

    return dict(
        production_ml_score=prod_ml_score,           # 0–3 additive
        has_ownership_evidence=has_ownership,
        ownership_excerpt=ownership_excerpt,
        has_deployment_language=has_deployment,
        deployment_excerpt=deployment_excerpt,
        specificity_marker_count=specificity_count,
        per_role_signals=per_role,
    )


# ---- gate2.ipynb cell [17] ----
def gate2_verdict(row: pd.Series) -> dict:
    """
    Run all Gate 2 sub-checks and return a single flat audit record.

    Every code path returns the same set of keys so DataFrame.from_records
    produces a consistent column layout. Missing values are None.
    """
    career   = row.career_history or []
    summary  = row.profile_summary or ""
    yoe      = row.profile_years_of_experience or 0
    all_desc = _all_descriptions(career)

    # ── Step 1: Structural checks ─────────────────────────────────────────────
    cons_res   = check_consulting(career, all_desc)
    res_res    = check_research(career, all_desc)
    snc_res    = check_senior_non_coder(career, yoe, all_desc)
    yoe_res    = check_yoe_consistency(career, yoe)

    # Run all three before deciding so we can report all failures at once
    struct_fails = []
    if cons_res["verdict"] == "DISQUALIFY":
        struct_fails.append(f"[consulting] {cons_res['reason']}")
    if res_res["verdict"] == "DISQUALIFY":
        struct_fails.append(f"[research] {res_res['reason']}")
    if yoe_res["verdict"] == "DISQUALIFY":                                   # NEW
        struct_fails.append(f"[yoe_consistency] {yoe_res['reason']}")

    # ── Steps 2–5 always run (needed for scoring even if structurally passing) ─
    dup_res  = check_duplicate_descriptions(career)
    ml_res   = check_ml_presence(career, summary)
    api_res  = check_api_enthusiast(career, summary)
    prod_res = check_production_ml(career, summary)

    # ── Determine verdict ─────────────────────────────────────────────────────

    if struct_fails:
        verdict = "DISQUALIFY"
        reason  = "; ".join(struct_fails)
        step_failed = "structural"

    elif ml_res['ml_presence_level'] in ('none', 'weak'):
        verdict, reason, step_failed = (
            'DISQUALIFY',
            f"ml_presence_level='{ml_res['ml_presence_level']}' below moderate threshold",
            'ml_presence'
        )

    elif api_res["is_api_enthusiast"]:
        verdict = "DISQUALIFY"
        reason  = (
            f"API enthusiast: {api_res['consumer_pattern_hits']} consumer hits, "
            f"{api_res['stuffer_pattern_hits']} stuffer hits — "
            "no ownership evidence, no specificity markers"
        )
        step_failed = "api_enthusiast"

    else:
        verdict = "PASS"
        reason  = (
            f"ml_presence={ml_res['ml_presence_level']}, "
            f"prod_ml_score={prod_res['production_ml_score']}/3, "
            f"desc_reliability={dup_res['description_reliability']}"
        )
        step_failed = None

    return dict(
        # ── Gate decision ──────────────────────────────────────────────────────
        gate2_verdict=verdict,
        gate2_reason=reason,
        gate2_step_failed=step_failed,

        # ── Structural meta ───────────────────────────────────────────────────
        struct_consulting_months   = cons_res["consulting_months"],
        struct_product_months      = cons_res["product_months"],
        struct_consulting_ratio    = cons_res["consulting_ratio"],
        struct_research_months     = res_res["research_months"],
        struct_research_ratio      = res_res["research_ratio"],
        struct_snc_verdict         = snc_res.get("verdict"),
        struct_snc_reason          = snc_res.get("reason"),
        struct_snc_non_coder_title = snc_res.get("non_coder_title"),
        struct_delegation_excerpt  = snc_res.get("delegation_excerpt"),
        struct_yoe_stated          = yoe_res["stated_yoe"],               # NEW
        struct_yoe_actual          = yoe_res["actual_yoe"],               # NEW
        struct_yoe_gap             = yoe_res["yoe_gap"],                  # NEW

        # ── Description authenticity ──────────────────────────────────────────
        dup_reliability          = dup_res["description_reliability"],
        dup_unique_desc_count    = dup_res["unique_description_count"],
        dup_total_desc_count     = dup_res["total_descriptions"],
        dup_pairs                = dup_res["duplicate_pairs"],

        # ── ML presence ───────────────────────────────────────────────────────
        ml_presence_level        = ml_res["ml_presence_level"],
        ml_keyword_hits_total    = ml_res["total_ml_keyword_hits"],
        ml_per_role_hits         = ml_res["per_role_ml_hits"],

        # ── API enthusiast ────────────────────────────────────────────────────
        api_consumer_hits        = api_res["consumer_pattern_hits"],
        api_stuffer_hits         = api_res["stuffer_pattern_hits"],
        api_has_ownership        = api_res["has_ownership_evidence"],
        api_specificity_hits     = api_res["specificity_marker_hits"],
        is_api_enthusiast        = api_res["is_api_enthusiast"],

        # ── Production ML signals (forwarded to Scoring Layer 1) ──────────────
        prod_ml_score            = prod_res["production_ml_score"],
        prod_has_ownership       = prod_res["has_ownership_evidence"],
        prod_ownership_excerpt   = prod_res["ownership_excerpt"],
        prod_has_deployment      = prod_res["has_deployment_language"],
        prod_deployment_excerpt  = prod_res["deployment_excerpt"],
        prod_specificity_count   = prod_res["specificity_marker_count"],
        prod_per_role_signals    = prod_res["per_role_signals"],   # list of dicts

        # ── Notice period (metadata only — no score impact) ───────────────────
        notice_period_flag       = _notice_flag(row.notice_period_days),
    )


# ---- runtime wrapper (gate2.ipynb cell 18, operating on a DataFrame) ----
def run_gate2(survivors: pd.DataFrame) -> pd.DataFrame:
    """Adds all Gate 2 audit columns plus gate2_passed to the Gate 1 survivors."""
    survivors = survivors.copy()
    records = [gate2_verdict(row) for row in survivors.itertuples()]
    gate2_df = pd.DataFrame.from_records(records)
    for col in gate2_df.columns:
        survivors[col] = gate2_df[col].values
    survivors["gate2_passed"] = survivors["gate2_verdict"] == "PASS"
    return survivors
