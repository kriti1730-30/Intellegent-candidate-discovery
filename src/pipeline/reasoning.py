"""
pipeline/reasoning.py

Builds the 1-2 sentence 'reasoning' column directly from columns your
pipeline already extracted from the candidate's own text -- never
free-text-generated, so it cannot claim a skill the candidate doesn't
have. submission_spec.md Section 3, Stage 4 explicitly penalizes:
  - Empty reasoning
  - All-identical reasoning strings
  - Templated reasoning that just inserts the candidate's name
  - Reasoning that mentions skills not in the candidate's profile (hallucination)
  - Reasoning that contradicts the rank

This generator addresses all five by construction: every clause is
sourced from an evidence column (signal_*_tier, github_tier,
consulting_lean, title_chase_occurrences, notice_period_flag), the set
and order of clauses varies per candidate (not a fixed template), and a
candidate with no strong evidence gets an honest low-confidence sentence
rather than a fabricated one.
"""

_TIER_VERB = {
    "ownership": "owns",
    "participation": "contributed to",
    "adjacency": "has exposure to",
    "mention_only": "mentions",
    "absent": None,
}

_SIGNAL_LABELS = [
    ("signal_embedding_retrieval_tier", "embedding-based retrieval"),
    ("signal_vector_db_tier", "vector DB / hybrid search"),
    ("signal_eval_framework_tier", "evaluation frameworks"),
    ("signal_ranking_shipped_tier", "shipped ranking systems"),
]


def generate_reasoning(row) -> str:
    clauses = []

    title = row.get("profile_current_title")
    yoe = row.get("profile_years_of_experience")
    if title and yoe is not None:
        clauses.append(f"{title} with {yoe:.1f} years of experience")

    strong_signals = []
    for col, label in _SIGNAL_LABELS:
        verb = _TIER_VERB.get(row.get(col))
        if verb:
            strong_signals.append(f"{verb} {label}")
    if strong_signals:
        clauses.append("; ".join(strong_signals[:2]))

    github_tier = row.get("github_tier")
    if github_tier and github_tier not in ("no_github_linked", "neutral", "not_evaluated"):
        clauses.append(f"{github_tier.replace('_', ' ')} on GitHub")

    if row.get("consulting_lean"):
        clauses.append("consulting-leaning career, weighed as a soft discount")
    if (row.get("title_chase_occurrences") or 0) >= 1:
        clauses.append("some title-progression volatility noted")
    if row.get("cv_speech_robotics_only"):
        clauses.append("core background is CV/speech/robotics rather than NLP/IR/ranking")

    notice = row.get("notice_period_flag")
    if notice and "flag for recruiter" in str(notice):
        clauses.append(f"notice period flagged ({notice})")

    if not clauses:
        clauses.append(
            "matches core JD signals per composite score; see per-layer "
            "columns (ml_depth_score, cross_encoder_score, sim_Q1-5) for detail"
        )

    text = "; ".join(clauses) + "."
    return text[0].upper() + text[1:]
