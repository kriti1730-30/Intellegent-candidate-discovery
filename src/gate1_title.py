"""Gate 1 (title + current-role evidence) -- library cells of gate1_title.ipynb, verbatim."""
import re

import pandas as pd

from constants import (
    BASE_ROLE_NOUNS,
    BORDERLINE_ROLE_PATTERNS,
    HARD_DISQUALIFY_ROLE_PATTERNS,
    HARD_PASS_ROLE_PATTERNS,
    PHYSICAL_DOMAIN_MODIFIERS,
    SENIORITY_PREFIXES,
    TECH_DOMAIN_MODIFIERS,
    TECH_INDUSTRIES,
    ADJACENCY_PHRASE_MARKERS,
    OWNERSHIP_VERB_ALT,
    OWNERSHIP_EVIDENCE_WORD_GAP,
    GENERAL_TECH_ARTIFACT_ALT,
    TECH_TOOL_TOKENS,
    MIN_TOOL_HITS_FOR_RESCUE
)


# ---- gate1_title.ipynb cell [2] ----
_MIN_SUBSTR_PASS_LEN = 9  # guards short generic tokens from over-matching via substring

_OWNERSHIP_VERB_ALT = (
    r"(?:built|build|trained|train|shipped|ship|deployed|deploy|launched|launch|"
    r"productionized|owns?|owned|led|leads?|designed|design|architected|architect|"
    r"fine[\s-]?tuned|developed|develop)"
)
_ARTIFACT_ALT = (
    r"(?:ranking model|recommendation system|recommendation model|retrieval system|"
    r"search system|ranking system|embedding pipeline|vector search|semantic search|"
    r"ml model|machine learning model|nlp model|language model|neural network|"
    r"rag (?:system|pipeline)|recommender|ranking|retrieval|embeddings?|relevance model|"
    r"classifier|llms?|rag)"
)
_WORD_GAP = r"(?:\s+\S+){0,6}"

_OWNERSHIP_EVIDENCE_PATTERN = re.compile(
    rf"\b{_OWNERSHIP_VERB_ALT}\b{_WORD_GAP}\s+\b{_ARTIFACT_ALT}\b"
    rf"|\b{_ARTIFACT_ALT}\b{_WORD_GAP}\s+\b{_OWNERSHIP_VERB_ALT}\b",
    re.IGNORECASE,
)
_ADJACENCY_PATTERNS = [re.compile(p, re.IGNORECASE) for p in ADJACENCY_PHRASE_MARKERS]


# quick self-test — confirms the old unbounded-regex false positive is gone
_false_positive_text = (
    "Content writing and SEO strategy for a tech-focused publication. Wrote "
    "longform articles on developer tools, cloud platforms, and AI/ML topics — "
    "including some that ranked on the first page of search for high-competition "
    "keywords. Managed a freelance writer pool and the editorial calendar. Recent "
    "work has been on AI-assisted content production, using LLM tools for research."
)
assert _OWNERSHIP_EVIDENCE_PATTERN.search(_false_positive_text) is None, (
    "Bounded matcher should NOT flag this content-writer text as ownership evidence"
)


# ---- gate1_title.ipynb cell [3] ----
_GENERAL_TECH_OWNERSHIP_PATTERN = re.compile(
    rf"\b{OWNERSHIP_VERB_ALT}\b{OWNERSHIP_EVIDENCE_WORD_GAP}\s+\b{GENERAL_TECH_ARTIFACT_ALT}\b"
    rf"|\b{GENERAL_TECH_ARTIFACT_ALT}\b{OWNERSHIP_EVIDENCE_WORD_GAP}\s+\b{OWNERSHIP_VERB_ALT}\b",
    re.IGNORECASE,
)
_TECH_TOOL_RE = [re.compile(t, re.IGNORECASE) for t in TECH_TOOL_TOKENS]

def _count_tech_tool_hits(text: str) -> int:
    if not text:
        return 0
    return sum(1 for pat in _TECH_TOOL_RE if pat.search(text))


# ---- gate1_title.ipynb cell [4] ----
def _normalise(text: str) -> str:
    """'Senior ML Engineer!' -> 'senior ml engineer' ; '.NET Developer' -> '.net developer'"""
    text = (text or "").lower().strip()
    text = re.sub(r"[^\w\s.\-]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def _strip_seniority(title_norm: str) -> str:
    """'senior ml engineer' -> 'ml engineer'"""
    tokens = title_norm.split()
    while tokens and tokens[0] in SENIORITY_PREFIXES:
        tokens = tokens[1:]
    return " ".join(tokens)


def _first_match(text: str, compiled_patterns) -> str | None:
    if not text:
        return None
    if not isinstance(compiled_patterns, list):
        compiled_patterns = [compiled_patterns]
    for pat in compiled_patterns:
        m = pat.search(text)
        if m:
            return m.group(0)
    return None


# ---- gate1_title.ipynb cell [5] ----
def _get_current_role_text(profile_summary: str, career_history: list) -> str:
    current_entry = next((e for e in career_history if e.get("is_current")), None)
    if current_entry is None and career_history:
        current_entry = career_history[0]
    description = (current_entry or {}).get("description", "") or ""
    return f"{description} {profile_summary or ''}".strip()


def _check_current_role_evidence(profile_summary: str, career_history: list,
                                  allow_general_tech: bool = False) -> dict:
    """
    Returns evidence found in the current-role text (description + summary).

    ml_ownership_excerpt   — ML-specific ownership evidence (used everywhere).
    general_tech_excerpt   — general SWE/data-eng ownership evidence, only
                              populated when allow_general_tech=True (Gate 1
                              BORDERLINE path). Never used for HARD_DISQUALIFY
                              titles or by Gate 2 / Scoring Layer 1.
    tool_hit_count         — distinct TECH_TOOL_TOKENS present, only counted
                              when allow_general_tech=True.
    has_ownership_evidence — True if EITHER rescue path fires.
    evidence_type          — 'ml_ownership' | 'general_tech' | 'tool_density' | None
    """
    text = _get_current_role_text(profile_summary, career_history)

    ml_excerpt = _first_match(text, _OWNERSHIP_EVIDENCE_PATTERN)
    general_tech_excerpt = None
    tool_hits = 0
    evidence_type = None

    if ml_excerpt:
        evidence_type = "ml_ownership"
    elif allow_general_tech:
        general_tech_excerpt = _first_match(text, _GENERAL_TECH_OWNERSHIP_PATTERN)
        if general_tech_excerpt:
            evidence_type = "general_tech"
        else:
            tool_hits = _count_tech_tool_hits(text)
            if tool_hits >= MIN_TOOL_HITS_FOR_RESCUE:
                evidence_type = "tool_density"

    adjacency_excerpt = (
        _first_match(text, _ADJACENCY_PATTERNS) if evidence_type is None else None
    )

    return {
        "has_ownership_evidence": evidence_type is not None,
        "evidence_type": evidence_type,
        "ownership_excerpt": ml_excerpt or general_tech_excerpt,
        "tool_hit_count": tool_hits,
        "adjacency_excerpt": adjacency_excerpt,
    }


# ---- gate1_title.ipynb cell [6] ----
def _has_tech_title_in_history(career_history: list) -> bool:
    for entry in career_history:
        role = _strip_seniority(_normalise(entry.get("title") or ""))
        if role in HARD_PASS_ROLE_PATTERNS:
            return True
        for pattern in HARD_PASS_ROLE_PATTERNS:
            if len(pattern) >= _MIN_SUBSTR_PASS_LEN and pattern in role:
                return True
        if any(noun in role for noun in BASE_ROLE_NOUNS):
            if any(mod in role for mod in TECH_DOMAIN_MODIFIERS):
                return True
    return False


def _industry_is_tech(industry: str) -> bool:
    norm = _normalise(industry)
    return any(t in norm for t in TECH_INDUSTRIES)


# ---- gate1_title.ipynb cell [7] ----
def _classify_role_with_base_noun(role_norm: str) -> tuple[str, str]:
    if role_norm in HARD_DISQUALIFY_ROLE_PATTERNS:
        return "DISQUALIFY", f"exact disqualify match: '{role_norm}'"
    for pattern in HARD_DISQUALIFY_ROLE_PATTERNS:
        if len(pattern) >= _MIN_SUBSTR_PASS_LEN and pattern in role_norm:
            return "DISQUALIFY", f"substring disqualify match: '{pattern}'"
    for mod in PHYSICAL_DOMAIN_MODIFIERS:
        if mod in role_norm:
            return "DISQUALIFY", f"physical domain modifier: '{mod}'"
    for mod in TECH_DOMAIN_MODIFIERS:
        if mod in role_norm:
            return "PASS", f"tech domain modifier: '{mod}'"
    return "PASS", "unknown modifier, benefit of doubt"


def gate1_verdict(current_title: str, current_industry: str,
                   career_history: list, profile_summary: str) -> dict:
    audit = {
        "title_raw": current_title,
        "role_normalized": None,
        "verdict": None,
        "reason": None,
        "evidence_checked": False,
        "evidence_type": None,
        "ownership_excerpt": None,
    }

    role_norm = _strip_seniority(_normalise(current_title))
    audit["role_normalized"] = role_norm

    if not role_norm:
        audit.update(verdict="DISQUALIFY", reason="empty/missing title")
        return audit

    # STEP 1 — exact hard-pass (unchanged)
    if role_norm in HARD_PASS_ROLE_PATTERNS:
        audit.update(verdict="PASS", reason="exact hard-pass title match")
        return audit

    # STEP 2 — base role noun -> domain-modifier routing (unchanged: ML-only rescue)
    if any(noun in role_norm for noun in BASE_ROLE_NOUNS):
        sub_verdict, sub_reason = _classify_role_with_base_noun(role_norm)
        if sub_verdict == "DISQUALIFY":
            ev = _check_current_role_evidence(profile_summary, career_history,
                                               allow_general_tech=False)
            audit["evidence_checked"] = True
            audit["evidence_type"] = ev["evidence_type"]
            audit["ownership_excerpt"] = ev["ownership_excerpt"]
            if ev["has_ownership_evidence"]:
                audit.update(
                    verdict="BORDERLINE",
                    reason=f"{sub_reason}; overridden by current-role ownership "
                           f"evidence: \"{ev['ownership_excerpt']}\"",
                )
            else:
                audit.update(verdict="DISQUALIFY",
                              reason=f"{sub_reason}; no ownership evidence in current role")
        else:
            audit.update(verdict=sub_verdict, reason=sub_reason)
        return audit

    # STEP 3 — exact/substring hard-disqualify (non-engineer titles)
    # UNCHANGED: ML-specific ownership evidence only. See constants.py note —
    # validated empty at general-tech threshold across all 45,741 candidates
    # in this bucket, and the JD explicitly treats these domains as absolute.
    is_hard_dq = role_norm in HARD_DISQUALIFY_ROLE_PATTERNS or any(
        len(p) >= _MIN_SUBSTR_PASS_LEN and p in role_norm
        for p in HARD_DISQUALIFY_ROLE_PATTERNS
    )
    if is_hard_dq:
        ev = _check_current_role_evidence(profile_summary, career_history,
                                           allow_general_tech=False)
        audit["evidence_checked"] = True
        audit["evidence_type"] = ev["evidence_type"]
        audit["ownership_excerpt"] = ev["ownership_excerpt"]
        if ev["has_ownership_evidence"]:
            audit.update(
                verdict="BORDERLINE",
                reason=f"non-tech title '{role_norm}' overridden by current-role "
                       f"ownership evidence: \"{ev['ownership_excerpt']}\"",
            )
        else:
            audit.update(
                verdict="DISQUALIFY",
                reason=f"non-tech title '{role_norm}', no ownership evidence in "
                       f"current role/summary",
            )
        return audit

    # STEP 4 — borderline roles
    # FIXED: now also accepts general-tech ownership evidence and tool-density
    # evidence as rescue paths, not just ML-specific ownership. This is the
    # CAND_0001046 fix — see constants.py for the full root-cause writeup.
    is_borderline = role_norm in BORDERLINE_ROLE_PATTERNS or any(
        len(p) >= 5 and p in role_norm for p in BORDERLINE_ROLE_PATTERNS
    )
    if is_borderline:
        history_hit = _has_tech_title_in_history(career_history)
        industry_hit = _industry_is_tech(current_industry)
        ev = _check_current_role_evidence(profile_summary, career_history,
                                           allow_general_tech=True)
        audit["evidence_checked"] = True
        audit["evidence_type"] = ev["evidence_type"]
        audit["ownership_excerpt"] = ev["ownership_excerpt"]
        if history_hit or industry_hit or ev["has_ownership_evidence"]:
            reasons = []
            if history_hit:
                reasons.append("tech title found in career history")
            if industry_hit:
                reasons.append("current industry is tech")
            if ev["evidence_type"] == "ml_ownership":
                reasons.append(f"ML ownership evidence in current role: \"{ev['ownership_excerpt']}\"")
            elif ev["evidence_type"] == "general_tech":
                reasons.append(f"general tech ownership evidence in current role: \"{ev['ownership_excerpt']}\"")
            elif ev["evidence_type"] == "tool_density":
                reasons.append(f"tech tool density in current role ({ev['tool_hit_count']} distinct tools)")
            audit.update(verdict="BORDERLINE", reason="; ".join(reasons))
        else:
            audit.update(verdict="DISQUALIFY",
                          reason="borderline title with no supporting tech/industry/evidence signal")
        return audit

    # STEP 5 — substring hard-pass for longer compound titles not listed verbatim
    for pattern in HARD_PASS_ROLE_PATTERNS:
        if len(pattern) >= _MIN_SUBSTR_PASS_LEN and pattern in role_norm:
            audit.update(verdict="PASS", reason=f"substring hard-pass match: '{pattern}'")
            return audit

    # STEP 6 — unknown title, default benefit-of-doubt
    audit.update(verdict="BORDERLINE", reason="unknown/unrecognized title, default benefit-of-doubt")
    return audit
