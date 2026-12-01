"""README figures from a full run with --details-out.

    python rank.py --candidates <candidates.jsonl> --out outputs/submission.csv \
        --as-of 2026-07-02 --details-out outputs/full_run_details
    python scripts/make_figures.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DET = ROOT / "outputs" / "full_run_details"
FIG = ROOT / "docs" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3de"
BLUE, GRAY = "#2a78d6", "#b4b3ad"
plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "font.size": 10,
    "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlecolor": INK, "axes.titlelocation": "left",
})
SIM_COLS = ["sim_Q1_embedding_retrieval_production", "sim_Q2_evaluation_frameworks",
            "sim_Q3_vector_db_hybrid_search", "sim_Q4_shipping_ranking_product_company",
            "sim_Q5_scrappy_deep_ml_mindset"]


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / name, dpi=150)
    plt.close(fig)
    print("wrote", name)


def main():
    funnel = json.loads((DET / "funnel.json").read_text())
    g1 = pd.read_csv(DET / "gate1_verdicts.csv")
    g2 = pd.read_csv(DET / "gate2_failures.csv")
    s2 = pd.read_csv(DET / "gate2_passed_scores.csv")
    sl = pd.read_csv(DET / "shortlist_scores.csv")
    sub = pd.read_csv(ROOT / "outputs" / "submission.csv")
    top = sl[sl["candidate_id"].isin(sub["candidate_id"])]

    # 1. Funnel
    stages = [("loaded", "Candidate pool"), ("gate1", "Gate 1: role and domain"),
              ("gate2", "Gate 2: production-ML evidence"), ("shortlist", "Bi-encoder shortlist"),
              ("ranked", "Final ranking")]
    vals = [funnel[k] for k, _ in stages]
    fig, ax = plt.subplots(figsize=(8.5, 3.6))
    y = np.arange(len(stages))[::-1]
    ax.barh(y, vals, color=BLUE, height=0.6)
    for yi, v in zip(y, vals):
        ax.text(v + max(vals) * 0.01, yi, f"{v:,}  ({v / vals[0]:.1%})", va="center", fontsize=9.5, color=INK)
    ax.set_yticks(y)
    ax.set_yticklabels([label for _, label in stages])
    ax.set_xlim(0, max(vals) * 1.22)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.grid(axis="y", visible=False)
    ax.set_title("From 100,000 profiles to a top-100 shortlist")
    save(fig, "pipeline_funnel.png")

    # 2. Why candidates are removed
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.2))
    g1 = g1.set_index("verdict").reindex(["DISQUALIFY", "BORDERLINE", "PASS"]).reset_index()
    axes[0].barh(g1["verdict"].str.title(), g1["count"], color=BLUE, height=0.55)
    axes[0].set_title("Gate 1 verdicts (all profiles)")
    labels = {"ml_presence": "ML vocabulary too weak", "structural": "Structural (consulting, research,\nYOE mismatch)",
              "api_enthusiast": "API enthusiast\n(no ownership, no specifics)"}
    g2 = g2.sort_values("count")
    axes[1].barh([labels.get(s, s) for s in g2["step"]], g2["count"], color=BLUE, height=0.55)
    axes[1].set_title("Gate 2 rejections (Gate 1 survivors)")
    for ax, d in ((axes[0], g1), (axes[1], g2)):
        ax.grid(axis="y", visible=False)
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
        for yi, v in enumerate(d["count"]):
            ax.text(v, yi, f" {v:,}", va="center", fontsize=9, color=INK)
        ax.set_xlim(0, d["count"].max() * 1.25)
    save(fig, "gate_outcomes.png")

    # 3. Score layers: shortlist vs top 100
    sl = sl.assign(sim_mean=sl[SIM_COLS].mean(axis=1))
    top = top.assign(sim_mean=top[SIM_COLS].mean(axis=1))
    panels = [("ml_depth_score", "ML-depth score (layer 1)"), ("sim_mean", "Mean JD similarity (layer 2)"),
              ("cross_encoder_score", "Cross-encoder score (layer 3)"),
              ("behavioral_multiplier", "Behavioural multiplier")]
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.3))
    for ax, (col, label) in zip(axes, panels):
        lo, hi = sl[col].min(), sl[col].max()
        bins = np.linspace(lo, hi, 25) if hi > lo else 10
        ax.hist(sl[col], bins=bins, color=GRAY, label=f"Shortlist ({len(sl)})")
        ax.hist(top[col], bins=bins, color=BLUE, label=f"Top {len(top)}")
        ax.set_title(label, fontsize=10.5)
        ax.grid(axis="x", visible=False)
    axes[0].legend(frameon=False, fontsize=8.5)
    fig.suptitle("Where the final top 100 sit within the 500-candidate shortlist", x=0.01, ha="left",
                 fontweight="bold", color=INK, fontsize=12)
    save(fig, "score_layers.png")

    # 4. ML depth across all Gate 2 survivors
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    ax.hist(s2["ml_depth_score"], bins=np.linspace(0, 1, 26), color=BLUE, edgecolor=SURFACE, linewidth=1)
    ax.set_xlabel("ML-depth score (share of 5 core signals owned, with specificity bonus)")
    ax.set_ylabel("Candidates")
    ax.set_title(f"ML-depth evidence among the {len(s2):,} Gate 2 survivors")
    ax.grid(axis="x", visible=False)
    save(fig, "ml_depth_distribution.png")

    # 5. Final-score saturation (known limitation)
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    ax.hist(sl["final_score"], bins=np.linspace(0, sl["final_score"].max(), 30), color=BLUE,
            edgecolor=SURFACE, linewidth=1)
    n_one = int((sl["final_score"] >= 0.9999).sum())
    ax.set_xlabel("Final composite score")
    ax.set_ylabel("Shortlisted candidates")
    ax.set_title(f"Final scores: {n_one} shortlisted candidates reach the 1.0 cap")
    ax.grid(axis="x", visible=False)
    save(fig, "final_score_distribution.png")


if __name__ == "__main__":
    main()
