"""Gate 1 enrichment (title/industry tiers, per-entry SVO evidence) -- library cells of gate1_filter.ipynb, verbatim."""
import re

import pandas as pd

from constants import (
    BASE_ROLE_NOUNS,
    BORDERLINE_ROLE_PATTERNS,
    CONSULTING_FIRM_INDUSTRIES,
    HARD_DISQUALIFY_ROLE_PATTERNS,
    HARD_PASS_ROLE_PATTERNS,
    NON_TECH_INDUSTRIES,
    PHYSICAL_DOMAIN_MODIFIERS,
    RESEARCH_INDUSTRIES,
    SENIORITY_PREFIXES,
    TECH_DOMAIN_MODIFIERS,
    TECH_INDUSTRIES,
    TECH_ML_ROLE_PATTERNS,
    OWNERSHIP_VERB_ALT,
    ML_ARTIFACT_ALT,
    OWNERSHIP_EVIDENCE_WORD_GAP,
    ADJACENCY_PHRASE_MARKERS,
    CONSUMER_TOOL_PATTERNS,
    STUFFER_LANGUAGE_PATTERNS,
)


# ---- gate1_filter.ipynb cell [2] ----
_OWNERSHIP_PATTERN = re.compile(
    rf"\b{OWNERSHIP_VERB_ALT}\b{OWNERSHIP_EVIDENCE_WORD_GAP}\s+\b{ML_ARTIFACT_ALT}\b"
    rf"|\b{ML_ARTIFACT_ALT}\b{OWNERSHIP_EVIDENCE_WORD_GAP}\s+\b{OWNERSHIP_VERB_ALT}\b",
    re.IGNORECASE,
)
_ADJACENCY_PATTERNS  = [re.compile(p, re.IGNORECASE) for p in ADJACENCY_PHRASE_MARKERS]
_CONSUMER_PATTERNS   = [re.compile(p, re.IGNORECASE) for p in CONSUMER_TOOL_PATTERNS]
_STUFFER_PATTERNS    = [re.compile(p, re.IGNORECASE) for p in STUFFER_LANGUAGE_PATTERNS]

# self-test: the same false-positive text from Gate 1 must still not match
_false_positive_text = (
    "Content writing and SEO strategy for a tech-focused publication. Wrote "
    "longform articles on developer tools, cloud platforms, and AI/ML topics — "
    "including some that ranked on the first page of search for high-competition "
    "keywords. Recent work has been on AI-assisted content production."
)
assert _OWNERSHIP_PATTERN.search(_false_positive_text) is None


def _scan(text: str, patterns) -> dict:
    """Scan text against a list of compiled patterns (or one pattern).
    Returns {count, excerpt} — count of distinct pattern hits,
    not total occurrences (cheap and sufficient for our purposes)."""
    if not text:
        return {"count": 0, "excerpt": None}
    if not isinstance(patterns, list):
        patterns = [patterns]
    count = 0
    excerpt = None
    for pat in patterns:
        m = pat.search(text)
        if m:
            count += 1
            if excerpt is None:
                excerpt = m.group(0)
    return {"count": count, "excerpt": excerpt}


# ---- gate1_filter.ipynb cell [3] ----
def _normalise(text: str) -> str:
    text = (text or "").lower().strip()
    text = re.sub(r"[^\w\s.\-]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def _strip_seniority(title_norm: str) -> str:
    tokens = title_norm.split()
    while tokens and tokens[0] in SENIORITY_PREFIXES:
        tokens = tokens[1:]
    return " ".join(tokens)


_MIN_SUBSTR_LEN = 9


# ---- gate1_filter.ipynb cell [4] ----
 ## Title tier taxonomy
#
# Subdivides what Gate 1 already calls PASS/BORDERLINE into a richer
# 4-tier feature. ML-specific domain modifiers (ml, ai, nlp, computer
# vision, recommendation, ranking, information retrieval, research,
# applied, mlops) route base-role-noun titles to `tech_ml`; the
# remaining tech modifiers (software, cloud, backend, devops, …) route
# to `tech_general`.

ML_DOMAIN_MODIFIERS = {
    "ml", "machine learning", "ai", "artificial intelligence",
    "deep learning", "nlp", "natural language", "computer vision",
    "recommendation", "information retrieval", "ranking", "relevance",
    "research", "applied", "mlops",
}
GENERAL_DOMAIN_MODIFIERS = TECH_DOMAIN_MODIFIERS - ML_DOMAIN_MODIFIERS


def classify_title_tier(current_title: str) -> str:
    """Return one of: tech_ml | tech_general | borderline | non_tech."""
    role_norm = _strip_seniority(_normalise(current_title))
    if not role_norm:
        return "non_tech"

    # exact hard-pass: split by ML-specific vs general practitioner set
    if role_norm in HARD_PASS_ROLE_PATTERNS:
        return "tech_ml" if role_norm in TECH_ML_ROLE_PATTERNS else "tech_general"

    # base role noun -> domain-modifier routing
    if any(noun in role_norm for noun in BASE_ROLE_NOUNS):
        if role_norm in HARD_DISQUALIFY_ROLE_PATTERNS or any(
            len(p) >= _MIN_SUBSTR_LEN and p in role_norm for p in HARD_DISQUALIFY_ROLE_PATTERNS
        ):
            return "non_tech"
        if any(mod in role_norm for mod in PHYSICAL_DOMAIN_MODIFIERS):
            return "non_tech"
        if any(mod in role_norm for mod in ML_DOMAIN_MODIFIERS):
            return "tech_ml"
        if any(mod in role_norm for mod in GENERAL_DOMAIN_MODIFIERS):
            return "tech_general"
        return "tech_general"  # unknown modifier, benefit of doubt (matches Gate 1)

    # non-engineer hard disqualify
    if role_norm in HARD_DISQUALIFY_ROLE_PATTERNS or any(
        len(p) >= _MIN_SUBSTR_LEN and p in role_norm for p in HARD_DISQUALIFY_ROLE_PATTERNS
    ):
        return "non_tech"

    # borderline titles
    if role_norm in BORDERLINE_ROLE_PATTERNS or any(
        len(p) >= 5 and p in role_norm for p in BORDERLINE_ROLE_PATTERNS
    ):
        return "borderline"

    # long substring hard-pass match
    for pattern in HARD_PASS_ROLE_PATTERNS:
        if len(pattern) >= _MIN_SUBSTR_LEN and pattern in role_norm:
            return "tech_ml" if pattern in TECH_ML_ROLE_PATTERNS else "tech_general"

    return "borderline"  # unknown title, same default-leniency as Gate 1


# ---- gate1_filter.ipynb cell [5] ----
# ## Industry tier taxonomy

def classify_industry_tier(industry: str) -> str:
    """Return one of: tech | non_tech | research | consulting | unknown."""
    norm = _normalise(industry)
    if not norm:
        return "unknown"
    if any(t in norm for t in RESEARCH_INDUSTRIES):
        return "research"
    if any(t in norm for t in CONSULTING_FIRM_INDUSTRIES):
        return "consulting"
    if any(t in norm for t in TECH_INDUSTRIES):
        return "tech"
    if any(t in norm for t in NON_TECH_INDUSTRIES):
        return "non_tech"
    return "unknown"


# ---- gate1_filter.ipynb cell [6] ----
# ## Per-entry SVO evidence scan
#
# Scans EVERY career_history entry independently (no dedup here — that's
# Gate 2 CHECK 1's job) plus profile summary/headline separately.

def scan_career_history(career_history: list) -> list:
    """One evidence dict per career_history entry, in original order."""
    results = []
    for entry in career_history:
        desc = entry.get("description") or ""
        ownership = _scan(desc, _OWNERSHIP_PATTERN)
        adjacency = _scan(desc, _ADJACENCY_PATTERNS)
        consumer  = _scan(desc, _CONSUMER_PATTERNS)
        stuffer   = _scan(desc, _STUFFER_PATTERNS)
        results.append({
            "title": entry.get("title"),
            "company": entry.get("company"),
            "industry": entry.get("industry"),
            "industry_tier": classify_industry_tier(entry.get("industry") or ""),
            "duration_months": entry.get("duration_months"),
            "is_current": bool(entry.get("is_current")),
            "description": desc,
            "has_ownership": ownership["count"] > 0,
            "ownership_excerpt": ownership["excerpt"],
            "has_adjacency": adjacency["count"] > 0,
            "adjacency_excerpt": adjacency["excerpt"],
            "has_consumer": consumer["count"] > 0,
            "consumer_excerpt": consumer["excerpt"],
            "has_stuffer": stuffer["count"] > 0,
            "stuffer_excerpt": stuffer["excerpt"],
        })
    return results


def scan_profile_text(summary: str, headline: str) -> dict:
    combined = f"{summary or ''} {headline or ''}".strip()
    ownership = _scan(combined, _OWNERSHIP_PATTERN)
    consumer  = _scan(combined, _CONSUMER_PATTERNS)
    stuffer   = _scan(combined, _STUFFER_PATTERNS)
    return {
        "has_ownership": ownership["count"] > 0,
        "ownership_excerpt": ownership["excerpt"],
        "has_adjacency": _scan(combined, _ADJACENCY_PATTERNS)["count"] > 0,
        "has_consumer": consumer["count"] > 0,
        "consumer_excerpt": consumer["excerpt"],
        "has_stuffer": stuffer["count"] > 0,
        "stuffer_excerpt": stuffer["excerpt"],
    }
