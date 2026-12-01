"""Intelligent Candidate Discovery: Gradio sandbox for the Redrob ranking pipeline.

Run locally:  python app.py
Ranks an uploaded candidate pool (.jsonl / .jsonl.gz / .json, Redrob schema) or the bundled
50-candidate sample with exactly the code path of rank.py.
"""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("MODEL_CACHE_DIR", str(ROOT / "model_cache"))
CACHE = Path(os.environ["MODEL_CACHE_DIR"])

# Download the bi-encoder and cross-encoder once (network allowed only here),
# then rank.py loads them strictly offline.
if not CACHE.exists() or not any(CACHE.iterdir()):
    subprocess.run([sys.executable, str(ROOT / "src" / "pipeline" / "build_model_cache.py")], check=True)

import gradio as gr  # noqa: E402
import pandas as pd  # noqa: E402

import rank as ranker  # noqa: E402  (sets up sys.path and offline mode)
from pipeline.data_loader import load_candidates  # noqa: E402

SAMPLE = ROOT / "examples" / "sample_candidates.jsonl"
MAX_CANDIDATES = 2000
STAGE_LABELS = [("loaded", "Candidates loaded"), ("gate1", "Pass Gate 1 (role and domain)"),
                ("gate2", "Pass Gate 2 (ML production evidence)"), ("shortlist", "Cross-encoder shortlist"),
                ("ranked", "Ranked")]


def run(file, use_sample: bool, as_of: str, top_k: int):
    if use_sample or file is None:
        path = SAMPLE
    else:
        path = Path(file.name if hasattr(file, "name") else file)
    df = load_candidates(str(path))
    if len(df) > MAX_CANDIDATES:
        raise gr.Error(f"The hosted sandbox ranks up to {MAX_CANDIDATES:,} candidates; "
                       f"run rank.py locally for larger pools ({len(df):,} uploaded).")
    logs = []
    out, details = ranker.rank(df, top_k=int(top_k), as_of=(as_of or None), log=logs.append,
                               return_details=True)
    funnel = details["funnel"]
    md = "### Funnel\n" + "\n".join(
        f"- {label}: **{funnel[k]:,}**" for k, label in STAGE_LABELS if k in funnel)
    if out.empty:
        md += ("\n\nNo candidate passed both gates. That is expected for a small pool with no "
               "production ML profiles.")
        return md, pd.DataFrame(), pd.DataFrame(), None

    ranked = details["ranked"]
    table = ranked[["rank", "candidate_id", "profile_current_title", "profile_years_of_experience",
                    "final_score", "reasoning"]].rename(columns={
        "profile_current_title": "current title", "profile_years_of_experience": "years",
        "final_score": "score"})
    layers = ranked[["rank", "candidate_id", "ml_depth_score", "cross_encoder_score", "github_bonus",
                     "bonus_delta", "penalty_delta", "behavioral_multiplier", "content_score",
                     "final_score"]].round(3)
    csv = Path(tempfile.mkdtemp()) / "ranking.csv"
    out.to_csv(csv, index=False)
    return md, table, layers, str(csv)


with gr.Blocks(title="Intelligent Candidate Discovery", theme=gr.themes.Soft()) as demo:
    gr.Markdown(
        "# Intelligent Candidate Discovery\n"
        "India Runs Data & AI Challenge (Redrob): find the best candidates for a senior applied-ML / "
        "retrieval & ranking role in a pool of candidate profiles.\n\n"
        "Two rule-based gates remove clear mismatches. Four scoring layers then rate the rest: "
        "ML-depth evidence with governing-verb tiers, MiniLM bi-encoder similarity to five JD "
        "queries, an MS-MARCO cross-encoder re-rank, and bonus/penalty and hireability adjustments. "
        "Every reason shown is built from evidence found in the profile itself."
    )
    with gr.Row():
        with gr.Column(scale=1):
            use_sample = gr.Checkbox(value=True, label="Use the bundled 50-candidate sample")
            upload = gr.File(label="…or upload candidates (.jsonl, .jsonl.gz or .json, Redrob schema)",
                             file_types=[".jsonl", ".gz", ".json"])
            as_of = gr.Textbox(value="2026-07-02", label="As-of date for activity recency (YYYY-MM-DD)")
            top_k = gr.Slider(10, 100, value=100, step=10, label="Rows to return")
            go = gr.Button("Rank candidates", variant="primary")
        with gr.Column(scale=2):
            funnel = gr.Markdown()
            table = gr.Dataframe(label="Ranking", wrap=True)
            layers = gr.Dataframe(label="Per-layer scores")
            download = gr.File(label="Submission CSV (candidate_id, rank, score, reasoning)")
    upload.change(lambda f: gr.update(value=f is None), upload, use_sample)
    go.click(run, [upload, use_sample, as_of, top_k], [funnel, table, layers, download])

if __name__ == "__main__":
    demo.launch()
