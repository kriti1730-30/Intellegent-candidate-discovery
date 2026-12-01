# Changes to incorporate — Jul 2 audit follow-up

Grounded against your actual uploaded `.pkl` files (not just the notebooks), so the
numbers below are live, not estimated:

- `gate2.ipynb`'s YOE-gap distribution on your real 2,270-candidate Gate 2 PASS
  population: p99 = 0.20yr, then a clean empty gap, then the next candidate at
  1.92yr, max 11.43yr. **14/2,270** trip a 1.5yr threshold — including both
  honeypots you found manually (`CAND_0039754`, gap=8.03yr; `CAND_0093547`, gap=3.27yr).
- Schemas below (column names, presence of `ml_depth_score`, `github_bonus`,
  `sim_Q*`, `coarse_combined_score`, etc.) are copy-pasted from
  `pd.read_pickle(...).columns` on your actual files, not assumed.

Read in this order: §1–§4 are small, surgical edits to existing notebooks.
§5 is the new "glue" layer that syncs `scoring_layer3`, `bonus_penalty_layer`,
and `behavioural_multiplier` into one ranking. §6 is the sandbox/Docker piece.

---

## 1. Gate 2 — YOE-consistency honeypot check

**File:** `gate2.ipynb`
**Insert as a new cell** right after the `check_senior_non_coder` cell (id
`cb511882`) and before the `check_duplicate_descriptions` cell (id `8a1c7862`):

```python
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
```

**Then edit `gate2_verdict`** (cell `ee2d1082`). Two changes in the same block:

```python
# ── Step 1: Structural checks ─────────────────────────────────────────────
cons_res   = check_consulting(career, all_desc)
res_res    = check_research(career, all_desc)
snc_res    = check_senior_non_coder(career, yoe, all_desc)
yoe_res    = check_yoe_consistency(career, yoe)                         # NEW

# Run all before deciding so we can report all failures at once.
# NOTE: senior-non-coder is deliberately NOT gated here anymore -- audited
# as a no-op on this dataset's title vocabulary (0/100,000 hits on
# NON_CODER_TITLE_PATTERNS across the full raw pool) and too binary for
# what the JD itself calls a soft "we will probably not move forward"
# signal. Its raw signals (struct_snc_non_coder_title, struct_delegation_
# excerpt) are still computed and forwarded below; bonus_penalty_layer.ipynb
# turns them into a corroborated soft penalty post-Scoring-Layer-1 instead
# (§2 below).
struct_fails = []
if cons_res["verdict"] == "DISQUALIFY":
    struct_fails.append(f"[consulting] {cons_res['reason']}")
if res_res["verdict"] == "DISQUALIFY":
    struct_fails.append(f"[research] {res_res['reason']}")
if yoe_res["verdict"] == "DISQUALIFY":                                   # NEW
    struct_fails.append(f"[yoe_consistency] {yoe_res['reason']}")        # NEW
# <-- the old `if snc_res.get("verdict") == "DISQUALIFY": struct_fails.append(...)`
#     line is DELETED here.
```

And in the `return dict(...)` at the bottom of `gate2_verdict`, add three keys
right after `struct_delegation_excerpt`:

```python
        struct_snc_non_coder_title = snc_res.get("non_coder_title"),
        struct_delegation_excerpt  = snc_res.get("delegation_excerpt"),
        struct_yoe_stated          = yoe_res["stated_yoe"],               # NEW
        struct_yoe_actual          = yoe_res["actual_yoe"],               # NEW
        struct_yoe_gap             = yoe_res["yoe_gap"],                  # NEW
```

No other file needs to change for this — `dup_res`, `ml_res`, `api_res`, `prod_res`
and the rest of `gate2_verdict` are untouched.

---

## 2. Senior-non-coder — hard gate → corroborated soft penalty

**File:** `bonus_penalty_layer.ipynb`

Add a new penalty magnitude next to the existing ones (cell `e728b824`):

```python
PENALTY_SENIOR_NON_CODER = 0.10   # soft, corroborated version of the retired Gate 2 hard gate
```

Add a new detector function, right after `_detect_consulting_lean` /
`_detect_cv_speech_robotics_only` (cell `a4f862b1`):

```python
def _detect_senior_non_coder_soft(non_coder_title, delegation_excerpt,
                                   ml_depth_score, github_bonus) -> dict:
    """
    Soft downstream discount replacing the retired Gate 2 senior-non-coder
    hard gate. Title + delegation language ALONE is not damning -- a tech
    lead can still ship real work -- so this only fires when BOTH
    structural signals are present AND the independent downstream evidence
    (ml_depth_score, github_bonus) is also weak. Same "never gate on one
    weak signal, only on convergence of several" principle you already
    established for the GitHub layer.
    """
    has_structural_signal = bool(non_coder_title) and bool(delegation_excerpt)
    is_weak_evidence = (ml_depth_score or 0.0) < 0.3 and (github_bonus or 0.0) == 0.0
    fires = has_structural_signal and is_weak_evidence
    return {
        "senior_non_coder_penalty": PENALTY_SENIOR_NON_CODER if fires else 0.0,
        "senior_non_coder_soft_flag": fires,
    }
```

Wire it into `compute_bonus_penalty` (cell `c72bfbea`):

```python
def compute_bonus_penalty(row) -> dict:
    text = _dedup_text(row.career_history, row.dup_pairs, row.profile_summary)

    bonus_res   = _compute_bonuses(text)
    chase_res   = _detect_title_chasing(row.career_history)
    consult_res = _detect_consulting_lean(row.struct_consulting_months, row.struct_product_months)
    cv_res      = _detect_cv_speech_robotics_only(text)
    snc_res     = _detect_senior_non_coder_soft(                                   # NEW
        row.struct_snc_non_coder_title, row.struct_delegation_excerpt,             # NEW
        row.ml_depth_score, row.github_bonus,                                      # NEW
    )                                                                              # NEW

    penalty_delta = min(
        chase_res["title_chase_penalty"]
        + consult_res["consulting_lean_penalty"]
        + cv_res["cv_speech_robotics_penalty"]
        + snc_res["senior_non_coder_penalty"],                                     # NEW
        PENALTY_CAP,
    )

    return {
        "bonus_delta": bonus_res["bonus_delta"],
        "bonus_hits": bonus_res["bonus_hits"],
        "penalty_delta": round(penalty_delta, 4),
        "title_chase_occurrences": chase_res["title_chase_occurrences"],
        "title_chase_jumps": chase_res["title_chase_jumps"],
        "consulting_lean": consult_res["consulting_lean"],
        "cv_speech_robotics_only": cv_res["cv_speech_robotics_only"],
        "senior_non_coder_soft_flag": snc_res["senior_non_coder_soft_flag"],       # NEW
    }
```

⚠️ **Ordering requirement:** this only works if `bonus_penalty_layer` runs on a
dataframe that already has `ml_depth_score` (Scoring Layer 1) and `github_bonus`
(GitHub layer) columns — i.e. it must run *after* both, same as it already assumes
for `struct_consulting_months` (Gate 2). Your existing pipeline order already
satisfies this; §5 below wires it explicitly.

**Optional:** `PENALTY_CAP = 0.35` is now reachable with 4 stacked penalties
(0.15+0.08+0.20+0.10 = 0.53 > 0.35, so it'll usually clip). That's probably fine —
it just means "someone this red-flagged never fully recovers" — but flagging it as
a number you may want to revisit, same status as the rest of the bonus/penalty
magnitudes per your own docstring in that file.

---

## 3. Flip `USE_REAL_MODEL` in Scoring Layer 2

**File:** `scoring_layer2.ipynb`, cell `9ac1cb13`

```python
USE_REAL_MODEL = True   # flipped per Jul-02 audit: mock TF-IDF/SVD mode was
# masking real semantic signal -- correlation with ml_depth_score was only
# 0.327 in mock mode, and 66.2% of the mock-mode top-500 had zero ownership
# evidence on embedding_retrieval/vector_db/eval_framework combined.
# Needs `pip install sentence-transformers` (pulls torch as a dependency).
# On your dev machine this downloads weights from the HF Hub the first time
# (network required once, then cached locally). For the Section-3/10.5
# no-network sandbox and Stage-3 reproduction, don't rely on that first-run
# download -- use pipeline/model_cache.py instead (§6), which bakes the
# weights into the Docker image at build time and forces offline loading
# at run time.
```

No other change needed in that cell — `MODEL_NAME` already points at
`sentence-transformers/all-MiniLM-L6-v2`, which is what `build_encoder()`
already loads when `USE_REAL_MODEL=True`.

---

## 4. Blend `ml_depth_score` into top-500 selection

**File:** `scoring_layer2.ipynb`, cell `8f1b34a2` (the "Coarse combined score for
top-500 selection" cell). Replace:

```python
df["coarse_combined_score"] = df[sim_cols].mean(axis=1)
```

with:

```python
# Blend ml_depth_score into the shortlist-selection criterion itself, not
# just the bi-encoder mean. Audit finding: in mock mode, 66.2% of the
# top-500 had ZERO ownership evidence on the 3 core signals combined --
# the coarse score alone couldn't discriminate core-fit from adjacent
# (e.g. classical ML / CV / forecasting) candidates. ml_depth_score is
# already a reliable, independently-validated 0-1 signal (Scoring Layer 1
# spot-checked against CAND_0000031 gold standard), so this is a
# safeguard against embedding-model noise silently pushing a well-
# evidenced candidate out of the shortlist -- NOT a replacement for real
# semantic scoring, which is why the weight is 0.3, not 0.5+.
COARSE_SCORE_ML_DEPTH_WEIGHT = 0.3

_sim_mean = df[sim_cols].mean(axis=1)
_spread = _sim_mean.max() - _sim_mean.min()
# min-max normalize the sim mean to 0-1 so it's on a comparable scale to
# ml_depth_score before blending (raw cosine sims from a real bi-encoder
# sit in a very different range than ml_depth_score's 0-1 scale).
_sim_mean_norm = (_sim_mean - _sim_mean.min()) / _spread if _spread > 1e-9 else _sim_mean

df["coarse_combined_score"] = (
    (1 - COARSE_SCORE_ML_DEPTH_WEIGHT) * _sim_mean_norm
    + COARSE_SCORE_ML_DEPTH_WEIGHT * df["ml_depth_score"]
)
```

`ml_depth_score` is already present in `candidates_scored1_github.pkl`
(Scoring Layer 2's `INPUT_PATH`), confirmed against your actual uploaded file —
no upstream change needed.

---

## 5. Syncing `scoring_layer3`, `bonus_penalty_layer`, `behavioural_multiplier`

**The actual problem:** each of these three files already computes a real,
correct signal (`cross_encoder_score`, `bonus_delta`/`penalty_delta`,
`behavioral_multiplier`) — but nothing ever *combines* them into one ranking
score. Right now they're three parallel, disconnected columns. That's the
"not synced logically" symptom.

**The fix** is one new file that doesn't exist yet, `pipeline/scoring_layer4_final_composite.py`
(this is genuinely a new "Scoring Layer 4" per your architecture's own
numbering — Layer 1 = ml_depth, Layer 2 = semantic sims, Layer 3 = cross-encoder,
bonus/penalty + behavioral = adjustments, and now Layer 4 = the composite that
actually ranks people):

```python
"""
pipeline/scoring_layer4_final_composite.py

FINAL COMPOSITE SCORE. Combines:
  - ml_depth_score          (Scoring Layer 1)
  - github_bonus            (GitHub layer, additive, 0-0.20)
  - sim_Q1..Q5              (Scoring Layer 2, semantic)
  - cross_encoder_score     (Scoring Layer 3, 0-1 after sigmoid)
  - bonus_delta/penalty_delta (bonus_penalty_layer, additive)
  - behavioral_multiplier   (behavioural_multiplier, multiplicative, 0.4-1.3)

into ONE final_score per candidate, then ranks.

Design (illustrative weights -- same status as bonus_penalty_layer's
BONUS_*/PENALTY_* magnitudes: direction and relative size are principled,
exact numbers are tunable):

    content_score = 0.35 * ml_depth_score
                  + 0.35 * cross_encoder_score
                  + 0.30 * normalized_mean(sim_Q1..Q5)

    base_score    = clip(content_score + github_bonus + bonus_delta - penalty_delta, 0, 1)

    final_score   = base_score * behavioral_multiplier

behavioral_multiplier is applied LAST and multiplicatively, per your own
architecture note in behavioural_multiplier.ipynb: "Will we actually be
able to hire this person?" -- applied LAST, separate from ML quality.
"""
import pandas as pd

W_ML_DEPTH  = 0.35
W_CROSS_ENC = 0.35
W_SIM_MEAN  = 0.30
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
            "behavioural_multiplier BEFORE this step -- see rank.py."
        )

    sim_mean = df[SIM_COLS].mean(axis=1)
    spread = sim_mean.max() - sim_mean.min()
    sim_mean_norm = (sim_mean - sim_mean.min()) / spread if spread > 1e-9 else sim_mean

    content_score = (
        W_ML_DEPTH   * df["ml_depth_score"]
        + W_CROSS_ENC * df["cross_encoder_score"]
        + W_SIM_MEAN  * sim_mean_norm
    )

    base_score = (content_score + df["github_bonus"] + df["bonus_delta"] - df["penalty_delta"]).clip(0.0, 1.0)

    df["content_score"] = content_score.round(4)
    df["base_score"]    = base_score.round(4)
    df["final_score"]   = (base_score * df["behavioral_multiplier"]).round(4)
    return df


def rank_candidates(df: pd.DataFrame, top_k: int = 100) -> pd.DataFrame:
    """Sort by final_score desc; ties broken by candidate_id ascending
    (submission_spec.md Section 3: 'break score ties deterministically')."""
    ranked = df.sort_values(["final_score", "candidate_id"], ascending=[False, True]).reset_index(drop=True)
    ranked = ranked.head(top_k).copy()
    ranked["rank"] = range(1, len(ranked) + 1)
    return ranked
```

Full file also included at `pipeline/scoring_layer4_final_composite.py` in this
bundle, byte-identical to the block above.

**Reasoning column generator** (`submission_spec.md` Section 3 penalizes hallucinated
or templated reasoning) — built entirely from already-extracted evidence columns,
never free-text-generated, so it can't claim a skill the candidate doesn't have.
See `pipeline/reasoning.py` in this bundle.

---

## 6. The sandbox constraint, and what "online" actually needs to mean

Quoting `submission_spec.md` Section 3 and 10.5 directly (I fetched the actual doc
from your upload rather than assuming):

> **You CANNOT, during the ranking step:** Call hosted LLM APIs. Use GPUs. Exceed
> the runtime/memory limits. ... Make sure your code runs locally on a 16 GB
> CPU-only machine within 5 minutes.

> **Your sandbox needs to:** Accept a small candidate sample (≤100 candidates) as
> input... Run your ranking system end-to-end and produce a ranked CSV... Complete
> within the compute budget (≤5 min on CPU).

Two different things were getting conflated in your message, so to be precise
about what I built:

- **"Precomputed / offline"** = `scoring_layer3_precompute.ipynb`'s cache, built
  ahead of time for the *known* 100K pool's candidate_ids. This only works for
  IDs it has already seen.
- **"Live / on-the-fly"** = the model runs *at request time*, computing embeddings
  for whatever candidate_ids show up in the input file — required for the sandbox
  because an arbitrary ≤100-candidate sample will have candidate_ids the
  precompute step never saw.
- Both of these must still run with **zero network** at ranking time (per Section 3)
  — the only way to get "live" AND "no network" is to bake the model weights into
  the Docker image at *build* time (network allowed then) and force
  offline-only loading at *run* time.

That's exactly what `pipeline/model_cache.py` + `build_model_cache.py` +
`pipeline/scoring_layer3_runtime.py` do:

- **Scoring Layer 2's bi-encoder** always runs live inside `rank.py` (Gate 1/2
  depend on the specific run's candidate set, so it can never be purely
  precomputed) — but loads from the offline-baked cache, so it needs no network.
- **Scoring Layer 3's cross-encoder** uses the precomputed cache when the
  candidate_id is known (near-instant, this is what keeps the full-100K Stage-3
  run inside 5 minutes), and falls back to live CPU inference — from the same
  offline-baked weights — only for cache-miss candidate_ids. In the sandbox case
  that's ≤100 candidates, which a CPU MiniLM cross-encoder scores in seconds, well
  inside budget. This is exactly what your own comment in
  `scoring_layer3_precompute.ipynb` already anticipated ("rank.py's runtime layer
  ... never invokes the model itself unless it hits a candidate_id that isn't
  cached ... see that file for why that matters for the Section 10.5 sandbox") —
  it just wasn't built yet. It's built now (`pipeline/scoring_layer3_runtime.py`).

New files for this, all included in this bundle:

| File | Purpose |
|---|---|
| `pipeline/model_cache.py` | Single place that forces `HF_HUB_OFFLINE=1` / `TRANSFORMERS_OFFLINE=1` and loads both models from the baked-in cache dir. Import this **before** anything else touches `sentence_transformers`/`transformers`. |
| `pipeline/build_model_cache.py` | **Build-time only.** Downloads both models once, with network, into `MODEL_CACHE_DIR`. Called from the Dockerfile, never from `rank.py`. |
| `pipeline/scoring_layer3_runtime.py` | The actual `scoring_layer3.py` your precompute notebook's comments already reference. Cache lookup + live CPU fallback for cache misses. |
| `pipeline/scoring_layer4_final_composite.py` | §5 above — the missing sync layer. |
| `pipeline/reasoning.py` | Evidence-grounded reasoning-column generator. |
| `pipeline/data_loader.py` | Thin runtime wrapper around your existing `dataLoader.ipynb` flattening logic — reads `.jsonl` or `.jsonl.gz`, arbitrary size. |
| `rank.py` | The single entry point `submission_spec.md` Section 10.3 asks for: `python rank.py --candidates ./candidates.jsonl --out ./submission.csv`. Same code path for the full 100K pool and the ≤100-candidate sandbox sample. |
| `Dockerfile` | Two-stage build: stage 1 has network and bakes in the models; stage 2 is the offline runtime image. |
| `requirements.txt` | Pinned deps, CPU-only torch. |

### One prerequisite you still need to do: convert 4 notebooks into importable modules

`rank.py` imports functions from your pipeline stages. Right now those stages are
notebook cells, not importable `.py` files. Three of your files are *already*
shaped as reusable functions and need **no change** — `apply_github_layer(df)`,
`apply_bonus_penalty_layer(df)`, `apply_behavioral_multiplier(df)` already exist
exactly as-is in `github_layer.ipynb`, `bonus_penalty_layer.ipynb`,
`behavioural_multiplier.ipynb`. Export each of those notebooks as a `.py` file
(`jupyter nbconvert --to script`) and you're done for those three.

Four files currently run as top-level procedural notebook code and need a thin
wrapper function added so `rank.py` can call them. This is mechanical — wrap the
existing body, change nothing else:

**`gate1_title.ipynb` + `gate1_filter.ipynb` → `gate1.py`:**
```python
def run_gate1(df: pd.DataFrame) -> pd.DataFrame:
    # ...paste the existing gate1_title.ipynb body here, operating on `df`
    # instead of re-reading from INPUT_PATH...
    # ...then paste gate1_filter.ipynb's title-tier / industry-tier /
    # SVO-evidence body, operating on the gate1-passed subset...
    return df  # with gate1_verdict / gate1_passed / title_tier / etc. columns added
```

**`gate2.ipynb` → `gate2.py`:**
```python
def run_gate2(survivors: pd.DataFrame) -> pd.DataFrame:
    # ...paste the existing body (Step 1-5, gate2_verdict, the list-comprehension
    # that builds `records`) here, operating on `survivors` instead of
    # re-reading INPUT_PATH...
    return survivors  # with gate2_verdict / gate2_passed / etc. columns added
```

**`scoring_layer1.ipynb` → `scoring_layer1.py`:**
```python
def apply_ml_depth_scoring(df: pd.DataFrame) -> pd.DataFrame:
    # ...paste the existing compute_ml_depth_score(row) + the
    # list-comprehension/merge body here...
    return df
```

**`scoring_layer2.ipynb` → `scoring_layer2.py`:**
```python
def apply_semantic_scoring(df: pd.DataFrame) -> pd.DataFrame:
    # ...paste the existing body (extract_weighted_roles, build_encoder,
    # encode queries + unique role texts, cosine_sim_matrix, the §4 blend
    # from above) here, operating on `df` instead of re-reading INPUT_PATH...
    return df  # with sim_Q1..Q5 / coarse_combined_score added
```

Nothing about your actual filtering/scoring *logic* changes in this step — it's
purely "wrap the notebook body in a function that takes/returns a DataFrame
instead of reading/writing pickles from hardcoded Windows paths," which you'll
also want anyway since `C:\Users\Asus\Downloads\...` obviously won't exist inside
the Docker container.

### Running it

```bash
docker build -t redrob-ranker .

# sandbox / small-sample check (Section 10.5) -- must finish in <5 min, no network:
docker run --rm --network none \
  -v $(pwd)/sandbox_sample.jsonl:/data/candidates_sample.jsonl:ro \
  -v $(pwd)/out:/data \
  redrob-ranker

# full 100K reproduction (Stage 3) -- same image, same command, bigger input:
docker run --rm --network none \
  -v $(pwd)/candidates.jsonl:/data/candidates_sample.jsonl:ro \
  -v $(pwd)/out:/data \
  redrob-ranker
```

`--network none` isn't required by the spec, but running it locally proves the
image is genuinely offline before you submit the sandbox link.

For the "docker pull + docker run link to a public registry image" sandbox
option specifically: push the built image (`docker push
yourorg/redrob-ranker:latest`) and put the `docker pull ... && docker run ...`
command in your `submission_metadata.yaml` / portal sandbox field.

---

## Full pipeline order (after all changes above)

```
candidates.jsonl(.gz)
  → data_loader.load_candidates
  → gate1.run_gate1                         (unchanged logic)
  → gate2.run_gate2                         (+ YOE check, §1; senior-non-coder now soft, §1)
  → scoring_layer1.apply_ml_depth_scoring   (unchanged logic)
  → github_layer.apply_github_layer         (unchanged logic)
  → scoring_layer2.apply_semantic_scoring   (real model now, §3; blended shortlist score, §4)
  → [top-500-or-fewer shortlist by coarse_combined_score]
  → scoring_layer3_runtime.score_cross_encoder   (cache hit for known IDs, live CPU fallback for sandbox, §6)
  → bonus_penalty_layer.apply_bonus_penalty_layer     (+ soft senior-non-coder, §2)
  → behavioural_multiplier.apply_behavioral_multiplier (unchanged logic)
  → scoring_layer4_final_composite.compute_final_composite + rank_candidates  (NEW, §5)
  → reasoning.generate_reasoning
  → submission.csv  (candidate_id, rank, score, reasoning)
```
