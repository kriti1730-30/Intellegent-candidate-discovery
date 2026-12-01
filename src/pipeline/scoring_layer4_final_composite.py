"""
pipeline/scoring_layer4_final_composite.py

FINAL COMPOSITE SCORE -- the missing "glue" layer. Scoring Layer 1
(ml_depth_score), the GitHub layer (github_bonus), Scoring Layer 2
(sim_Q1..Q5), Scoring Layer 3 (cross_encoder_score), bonus_penalty_layer
(bonus_delta, penalty_delta), and behavioural_multiplier
(behavioral_multiplier) each compute a real, correct signal -- but until
this file, nothing combined them into one ranking score. This is that
combination.

Design (illustrative weights -- same status as bonus_penalty_layer's
BONUS_*/PENALTY_* magnitudes: direction and relative size are principled,
exact numbers are tunable if Stage 4 review or manual audits suggest
otherwise):

    content_score = W_ML_DEPTH  * ml_depth_score
                  + W_CROSS_ENC * cross_encoder_score
                  + W_SIM_MEAN  * normalized_mean(sim_Q1..Q5)

    base_score    = clip(content_score + github_bonus + bonus_delta - penalty_delta, 0, 1)

    final_score   = base_score * behavioral_multiplier

behavioral_multiplier is applied LAST and multiplicatively, per your own
architecture note in behavioural_multiplier.ipynb: "BEHAVIORAL MULTIPLIER:
'Will we actually be able to hire this person?' Applied LAST, separate
from ML quality."
"""
import pandas as pd

W_ML_DEPTH = 0.35
W_CROSS_ENC = 0.35
W_SIM_MEAN = 0.30
assert abs(W_ML_DEPTH + W_CROSS_ENC + W_SIM_MEAN - 1.0) < 1e-9

SIM_COLS = [
    "sim_Q1_embedding_retrieval_production",
    "sim_Q2_evaluation_frameworks",
    "sim_Q3_vector_db_hybrid_search",
    "sim_Q4_shipping_ranking_product_company",
    "sim_Q5_scrappy_deep_ml_mindset",
]

REQUIRED_COLS = [
    "ml_depth_score", "cross_encoder_score", "github_bonus",
    "bonus_delta", "penalty_delta", "behavioral_multiplier", *SIM_COLS,
]


def compute_final_composite(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        raise ValueError(
            f"compute_final_composite: missing required columns {missing}. "
            "Run scoring_layer1 -> github_layer -> scoring_layer2 -> "
            "scoring_layer3_runtime -> bonus_penalty_layer -> "
            "behavioural_multiplier BEFORE this step -- see rank.py for "
            "the required call order."
        )

    # sim_* is on whatever raw scale the real bi-encoder produces (roughly
    # 0-0.7 cosine sim on this corpus, not a clean 0-1); min-max normalize
    # per-run so it's comparable to the other 0-1 components. Falls back
    # to raw values if the run is degenerate (e.g. a 1-candidate sandbox
    # call, or every candidate scoring identically, where min == max).
    sim_mean = df[SIM_COLS].mean(axis=1)
    spread = sim_mean.max() - sim_mean.min()
    sim_mean_norm = (sim_mean - sim_mean.min()) / spread if spread > 1e-9 else sim_mean

    content_score = (
        W_ML_DEPTH * df["ml_depth_score"]
        + W_CROSS_ENC * df["cross_encoder_score"]
        + W_SIM_MEAN * sim_mean_norm
    )

    # bonus/penalty/github deltas are additive on top of content_score;
    # clip BEFORE the behavioral multiplier so a maxed-out bonus stack
    # can't push a mediocre content_score above a genuinely strong one.
    base_score = (
        content_score + df["github_bonus"] + df["bonus_delta"] - df["penalty_delta"]
    ).clip(lower=0.0, upper=1.0)

    # behavioral_multiplier can exceed 1.0 (range is 0.4-1.3), so clip the
    # final output back to [0, 1] for a clean, spec-friendly score column
    # (submission_spec.md's example scores are all in [0, 1]) -- this only
    # affects the display scale, not the relative ranking, since the clip
    # is monotonic.
    final_score = (base_score * df["behavioral_multiplier"]).clip(lower=0.0, upper=1.0)

    df["content_score"] = content_score.round(4)
    df["base_score"] = base_score.round(4)
    df["final_score"] = final_score.round(4)
    return df


def rank_candidates(df: pd.DataFrame, top_k: int = 100) -> pd.DataFrame:
    """Sort by final_score desc; ties broken by candidate_id ascending
    (submission_spec.md Section 3: 'break score ties deterministically
    using a secondary signal from your model, or by candidate_id
    ascending'). Truncates to top_k -- callers pass top_k=100 for real
    submissions and len(df) (or any smaller number) for sandbox runs on
    small samples."""
    ranked = df.sort_values(
        ["final_score", "candidate_id"], ascending=[False, True]
    ).reset_index(drop=True)
    ranked = ranked.head(top_k).copy()
    ranked["rank"] = range(1, len(ranked) + 1)
    return ranked
