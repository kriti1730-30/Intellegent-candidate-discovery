#!/usr/bin/env python3
"""
rank.py -- single entry point (submission_spec.md Section 10.3):

    python rank.py --candidates ./candidates.jsonl --out ./submission.csv

Same code path for the full 100K pool and an arbitrary <=100-candidate
sandbox sample (Section 10.5). CPU only, no network at ranking time once the
model cache exists (python src/pipeline/build_model_cache.py, or the Docker
image, which bakes it in).

Pipeline: load -> Gate 1 -> Gate 2 -> Scoring Layer 1 (ML depth) -> GitHub
layer -> Scoring Layer 2 (bi-encoder) -> top-500 shortlist -> Scoring Layer 3
(cross-encoder) -> bonus/penalty -> behavioural multiplier -> Scoring Layer 4
(final composite) -> evidence-grounded reasoning.
"""
import argparse
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("MODEL_CACHE_DIR", str(ROOT / "model_cache"))

import pandas as pd  # noqa: E402

# model_cache MUST be imported before sentence_transformers/transformers
# touch the network anywhere in the process -- see model_cache.py.
import pipeline.model_cache  # noqa: E402,F401  (sets HF_HUB_OFFLINE etc.)

import behavioural_multiplier  # noqa: E402
from behavioural_multiplier import apply_behavioral_multiplier  # noqa: E402
from bonus_penalty_layer import apply_bonus_penalty_layer  # noqa: E402
from gate1 import run_gate1  # noqa: E402
from gate2 import run_gate2  # noqa: E402
from github_layer import apply_github_layer  # noqa: E402
from pipeline.data_loader import load_candidates  # noqa: E402
from pipeline.reasoning import generate_reasoning  # noqa: E402
from pipeline.scoring_layer3_runtime import score_cross_encoder  # noqa: E402
from pipeline.scoring_layer4_final_composite import (compute_final_composite,  # noqa: E402
                                                     rank_candidates)
from scoring_layer1 import apply_ml_depth_scoring  # noqa: E402
from scoring_layer2 import apply_semantic_scoring  # noqa: E402

ARTIFACTS_DIR = ROOT / "artifacts"
CROSS_ENCODER_CACHE_PATH = ARTIFACTS_DIR / "scoring_layer3_cache.pkl"
SHORTLIST_CAP = 500  # matches the precompute cache's coverage for the full pool
OUTPUT_COLUMNS = ["candidate_id", "rank", "score", "reasoning"]


def rank(candidates: pd.DataFrame, top_k: int = 100, as_of: str | None = None,
         log=print, return_details: bool = False):
    """Run the full pipeline on a loaded candidate DataFrame.

    Returns the submission frame (candidate_id, rank, score, reasoning) and,
    with return_details=True, also a dict of per-stage counts and the scored
    shortlist with every intermediate column.
    """
    behavioural_multiplier.AS_OF = as_of
    funnel = {"loaded": len(candidates)}

    df = run_gate1(candidates)
    survivors1 = df[df["gate1_passed"]].copy()
    funnel["gate1"] = len(survivors1)
    log(f"[rank] Gate 1: {len(survivors1):,} survive")

    survivors2 = run_gate2(survivors1) if len(survivors1) else survivors1.assign(gate2_passed=[])
    passed2 = survivors2[survivors2["gate2_passed"]].copy()
    funnel["gate2"] = len(passed2)
    log(f"[rank] Gate 2: {len(passed2):,} survive")

    if passed2.empty:
        empty = pd.DataFrame(columns=OUTPUT_COLUMNS)
        return (empty, {"funnel": funnel, "scored": passed2, "gate1": df, "gate2": survivors2}) \
            if return_details else empty

    scored1 = apply_ml_depth_scoring(passed2)
    scored1_gh = apply_github_layer(scored1)
    scored2 = apply_semantic_scoring(scored1_gh)

    shortlist_n = min(SHORTLIST_CAP, len(scored2))
    shortlist = scored2.sort_values("coarse_combined_score", ascending=False).head(shortlist_n).copy()
    funnel["shortlist"] = len(shortlist)
    log(f"[rank] shortlisted {len(shortlist):,} for cross-encoder re-ranking")

    shortlist = score_cross_encoder(shortlist, CROSS_ENCODER_CACHE_PATH)
    shortlist = apply_bonus_penalty_layer(shortlist)
    shortlist = apply_behavioral_multiplier(shortlist)

    final = compute_final_composite(shortlist)
    ranked = rank_candidates(final, top_k=min(top_k, len(final)))
    ranked["reasoning"] = ranked.apply(generate_reasoning, axis=1)
    funnel["ranked"] = len(ranked)

    out = ranked[["candidate_id", "rank", "final_score", "reasoning"]].rename(columns={"final_score": "score"})
    if return_details:
        return out, {"funnel": funnel, "scored": final, "ranked": ranked, "gate1": df,
                     "gate2": survivors2, "scored2": scored2}
    return out


DETAIL_COLS = ["candidate_id", "profile_current_title", "profile_years_of_experience", "ml_depth_score",
               "github_tier", "github_bonus", "coarse_combined_score", "cross_encoder_score",
               "bonus_delta", "penalty_delta", "behavioral_multiplier", "content_score", "base_score",
               "final_score", "sim_Q1_embedding_retrieval_production", "sim_Q2_evaluation_frameworks",
               "sim_Q3_vector_db_hybrid_search", "sim_Q4_shipping_ranking_product_company",
               "sim_Q5_scrappy_deep_ml_mindset"]


def save_details(details: dict, out_dir: Path) -> None:
    """Write the funnel and per-layer scores (no raw profile text) for analysis and figures."""
    import json
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "funnel.json").write_text(json.dumps(details["funnel"], indent=2))
    details["gate1"]["gate1_verdict"].value_counts().rename_axis("verdict").reset_index(name="count")         .to_csv(out_dir / "gate1_verdicts.csv", index=False)
    g2 = details["gate2"]
    g2.loc[~g2["gate2_passed"], "gate2_step_failed"].value_counts().rename_axis("step").reset_index(name="count")         .to_csv(out_dir / "gate2_failures.csv", index=False)
    s2 = details.get("scored2")
    if s2 is not None and len(s2):
        s2[[c for c in DETAIL_COLS if c in s2.columns]].to_csv(out_dir / "gate2_passed_scores.csv", index=False)
    sc = details["scored"]
    if len(sc):
        sc[[c for c in DETAIL_COLS if c in sc.columns]].to_csv(out_dir / "shortlist_scores.csv", index=False)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidates", required=True,
                    help="candidates.jsonl / .jsonl.gz / .json -- full 100K pool or a small sample")
    ap.add_argument("--out", required=True, help="Output CSV path")
    ap.add_argument("--top-k", type=int, default=100,
                    help="Rows to output (real submissions use 100; small samples may yield fewer)")
    ap.add_argument("--details-out", default=None,
                    help="Optional folder for funnel counts and per-layer scores (CSV/JSON)")
    ap.add_argument("--as-of", default=None,
                    help="Reference date (YYYY-MM-DD) for last-active recency. Default: today. "
                         "The published submission used 2026-07-02.")
    args = ap.parse_args()

    t0 = time.time()
    df = load_candidates(args.candidates)
    print(f"[rank] loaded {len(df):,} candidates from {args.candidates}")
    if args.details_out:
        out_df, details = rank(df, top_k=args.top_k, as_of=args.as_of, return_details=True)
        save_details(details, Path(args.details_out))
    else:
        out_df = rank(df, top_k=args.top_k, as_of=args.as_of)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(args.out, index=False)
    elapsed = time.time() - t0
    print(f"[rank] wrote {len(out_df)} rows -> {args.out} in {elapsed:.1f}s")
    if elapsed > 300:
        print("[rank] WARNING: exceeded the 5-minute budget (submission_spec.md Section 3).", file=sys.stderr)


if __name__ == "__main__":
    main()
