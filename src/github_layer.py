"""GitHub layer (additive bonus, never gates) -- library cells of github_layer.ipynb, verbatim."""
import pandas as pd


# ---- github_layer.ipynb cell [1] ----
def github_tier(score) -> tuple[str, float]:
    """Returns (tier_label, additive_bonus) for a raw github_activity_score value.

    -1 (no GitHub linked) -> neutral, 0.0 bonus. NOT a disqualifier -- never
    removes a candidate from the pool, at any point in this notebook.
    """
    if pd.isna(score) or float(score) == -1.0:
        return "no_github_linked", 0.0
    s = float(score)
    if s < 15:
        return "neutral", 0.0
    if s < 40:
        return "mild_bonus", 0.05
    if s < 70:
        return "moderate_bonus", 0.10
    return "strong_bonus", 0.20


# ---- github_layer.ipynb cell [2] ----
def apply_github_layer(scored_df: pd.DataFrame) -> pd.DataFrame:
    """
    Purely additive: adds github_tier / github_bonus columns.
    Does NOT filter, does NOT add a github_passed column, does NOT change
    row count. If you find yourself adding a boolean "passed" column here
    later, stop -- that's the bug this notebook exists to avoid reintroducing.
    """
    tiers = scored_df["github_activity_score"].apply(github_tier)
    scored_df = scored_df.copy()
    scored_df["github_tier"]  = [t[0] for t in tiers]
    scored_df["github_bonus"] = [t[1] for t in tiers]
    return scored_df
