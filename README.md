# Intelligent Candidate Discovery

**Redrob *Intelligent Candidate Discovery & Ranking* Challenge · India Runs Data & AI Challenge**

Given a pool of 100,000 candidate profiles, the system finds the 100 best candidates for Redrob
AI's *Senior AI Engineer (Founding Team)* role. The job asks for people who have shipped
embedding-based retrieval and ranking systems to real users, built evaluation frameworks, and
prefer shipping to research. The pipeline is a cascade:

1. Two rule-based gates remove clear mismatches cheaply.
2. Four scoring layers rate the remaining candidates.
3. Every candidate in the output gets a one-line reason built only from evidence found in their profile.

| | |
|---|---|
| **Final ranking** | [`outputs/submission.csv`](outputs/submission.csv) (top 100, valid against the challenge's format rules) |
| **Reproduce** | `python rank.py --candidates candidates.jsonl --out submission.csv --as-of 2026-07-02` |

![Funnel](docs/figures/pipeline_funnel.png)

---

## Contents
1. [How it works](#how-it-works)
2. [Results](#results)
3. [Run it](#run-it)
4. [Repository structure](#repository-structure)
5. [What changed when packaging](#what-changed-when-packaging)
6. [Known limitations](#known-limitations)

## How it works

| Stage | Module (notebook) | What it does |
|---|---|---|
| Load | `src/dataLoader.py` | Flattens the nested JSONL (profile, career history, 23 Redrob behavioural signals) into one typed row per candidate. |
| **Gate 1**: role and domain | `src/gate1.py` (`gate1_title.ipynb`, `gate1_filter.ipynb`) | Normalises the current title and routes it through hard-pass, base-noun + domain-modifier, hard-disqualify and borderline rules. A non-technical title is rescued only by bounded *ownership* evidence ("trained and shipped … ranking models") in the current role. Survivors get title and industry tiers and per-role evidence scans. |
| **Gate 2**: production-ML evidence | `src/gate2.py` (`gate2.ipynb`) | Structural checks (consulting-heavy or research-only careers, and a stated-vs-actual years-of-experience check that catches fabricated "honeypot" profiles), duplicate-description detection with TF-IDF, ML vocabulary strength, and an "API enthusiast" check (framework mentions with no ownership or specifics). |
| **Layer 1**: ML depth | `src/scoring_layer1.py` | For five core signals (embedding retrieval, vector DB, eval frameworks, shipped ranking, Python), finds the *governing verb* near each mention: ownership 1.0, participation 0.5, adjacency 0.2, mention 0.1. Adds specificity and rationale bonuses and discounts duplicated descriptions. |
| GitHub layer | `src/github_layer.py` | Additive bonus from `github_activity_score`; never filters. |
| **Layer 2**: semantic fit | `src/scoring_layer2.py` | `all-MiniLM-L6-v2` embeddings of recency-weighted role descriptions, compared with five JD query documents. A blend of mean similarity (70 %) and ML depth (30 %) picks a 500-candidate shortlist. |
| **Layer 3**: re-rank | `src/pipeline/scoring_layer3_runtime.py` | `ms-marco-MiniLM-L-6-v2` cross-encoder on the JD query and the candidate's three most recent roles plus summary; uses a precomputed cache when one exists. |
| Adjustments | `src/bonus_penalty_layer.py`, `src/behavioural_multiplier.py` | Bonuses: LoRA/PEFT, learning-to-rank, scale, HR-tech, open source. Penalties: title chasing, consulting lean, CV/speech-only background, senior non-coder. Then a 0.4–1.3 hireability multiplier from activity recency, recruiter response, interview completion and offer acceptance. |
| **Layer 4**: composite | `src/pipeline/scoring_layer4_final_composite.py` | `0.35·ML depth + 0.35·cross-encoder + 0.30·similarity`, plus bonuses minus penalties, clipped to [0, 1], times the multiplier. |
| Reasoning | `src/pipeline/reasoning.py` | Builds 1–2 sentences only from extracted evidence columns, so it cannot claim a skill that isn't in the profile. |

The exploratory notebooks for every stage are in [`src/`](src); `tests/` holds the Gate 1 test notebook.

## Results
Full 100,000-candidate run (`--as-of 2026-07-02`):

| Stage | Candidates | Share of pool |
|---|---|---|
| Pool | 100,000 | 100 % |
| Pass Gate 1 | 34,342 | 34.3 % |
| Pass Gate 2 | 2,256 | 2.3 % |
| Cross-encoder shortlist | 500 | 0.5 % |
| Final ranking | 100 | 0.1 % |

The Gate 1 and Gate 2 counts match the notebook runs exactly (34,342 and 2,256). The challenge's
gold-standard example profile, `CAND_0000031`, is ranked **#1**.

![Gate outcomes](docs/figures/gate_outcomes.png)

![ML depth](docs/figures/ml_depth_distribution.png)

![Score layers](docs/figures/score_layers.png)

## Run it

```bash
git clone https://github.com/kriti1730-30/Intellegent-candidate-discovery
cd Intellegent-candidate-discovery
pip install -r requirements-runtime.txt          # CPU-only torch + sentence-transformers
python src/pipeline/build_model_cache.py         # downloads the two MiniLM models once (~180 MB)

# 50-candidate sample (bundled)
python rank.py --candidates examples/sample_candidates.jsonl --out outputs/sample_ranking.csv --as-of 2026-07-02

# full pool (place the challenge's candidates.jsonl first; not redistributed here)
python rank.py --candidates candidates.jsonl --out outputs/submission.csv --as-of 2026-07-02 \
               --details-out outputs/full_run_details
python scripts/make_figures.py
```

`MODEL_CACHE_DIR` defaults to `./model_cache`. At ranking time the models load strictly offline
(`HF_HUB_OFFLINE=1`).

**Docker** (offline runtime image, as the challenge's sandbox spec requires):

```bash
docker build -t candidate-ranker .
docker run --rm --network none -v "$PWD/data:/data" candidate-ranker \
       --candidates /data/candidates.jsonl --out /data/submission.csv --as-of 2026-07-02
```

**Local demo:** `pip install gradio && python app.py`

**As a library:**
```python
import sys; sys.path.insert(0, ".")
import rank                                   # sets up paths and offline model loading
from pipeline.data_loader import load_candidates

df = load_candidates("examples/sample_candidates.jsonl")
ranking, details = rank.rank(df, top_k=100, as_of="2026-07-02", return_details=True)
```

`--as-of` fixes the reference date for the last-active recency signal. Without it the
behavioural layer uses today's date, as the notebook did, so scores drift as the data ages.

## Repository structure
```
├── rank.py                       single entry point (CLI + rank() function)
├── app.py                        Gradio sandbox
├── Dockerfile                    two-stage, offline runtime image
├── src/
│   ├── constants.py              shared vocabularies and patterns
│   ├── dataLoader.py
│   ├── gate1.py  gate1_title.py  gate1_filter.py  gate2.py
│   ├── scoring_layer1.py  github_layer.py  scoring_layer2.py
│   ├── bonus_penalty_layer.py  behavioural_multiplier.py
│   ├── pipeline/                 model_cache · build_model_cache · data_loader ·
│   │                             scoring_layer3_runtime · scoring_layer4_final_composite · reasoning
│   └── *.ipynb                   the exploratory notebook for each stage
├── examples/sample_candidates.jsonl    the challenge's public 50-candidate sample
├── outputs/submission.csv              final top-100 ranking
├── outputs/full_run_details/           funnel counts and per-layer scores of the full run
├── artifacts/                          optional precomputed cross-encoder cache
├── scripts/make_figures.py
└── docs/                               figures · redrob_audit_changes.md (the Jul-2 audit plan)
```

## What changed when packaging
The stages were developed as notebooks that read and write pickles at fixed local paths. To make
the pipeline runnable end to end, as described in
[`docs/redrob_audit_changes.md`](docs/redrob_audit_changes.md) §6:

- **Notebooks → modules.** The library cells of each notebook were copied verbatim into a `.py`
  module, plus a thin wrapper (`run_gate1`, `run_gate2`, `apply_ml_depth_scoring`,
  `apply_semantic_scoring`) that does what the notebook's "apply" cell did, on an in-memory DataFrame.
- **Fixed a broken edit in `scoring_layer2.ipynb`.** The shortlist-score cell had a stray `)=1)`
  left over from pasting in audit change §4. The module applies §4 as written: 70 % normalised
  similarity, 30 % ML depth.
- **Defined nine missing constants.** `bonus_penalty_layer.ipynb` imports pattern lists (LoRA/PEFT,
  learning-to-rank, distributed scale, HR-tech, open source, CV/speech/robotics, NLP/IR presence),
  a title-seniority map and the 18-month title-chasing window that `constants.py` never defined.
  They were added at the end of `constants.py`, following that layer's docstring, and are marked
  as tunable.
- **Reproducible recency.** `behavioural_multiplier.AS_OF` (set with `--as-of`) replaces "today"
  when given.
- `rank.py`, `Dockerfile` and `src/pipeline/` come from the Jul-2 audit bundle, with import paths
  adapted to this layout.

## Known limitations
- **Score saturation.** Layer 4 clips the base score to [0, 1] and then clips the final score
  (base × behavioural multiplier, which can reach 1.3) to [0, 1] as well. 76 of the final top 100
  hit 1.0, so their order falls back to the candidate-ID tie-break. Ranking on the unclipped
  product would separate them.
  ![Final scores](docs/figures/final_score_distribution.png)
- **Runtime.** The full 100,000-candidate run took 779 s (about 13 minutes) on a 16-core laptop
  CPU, over the challenge's 5-minute budget. Most of the time goes to the Python-level regex and
  TF-IDF checks in Gate 1 and Gate 2 over tens of thousands of profiles; the 50-candidate sample
  takes about 20 s, mostly model loading.
- The bonus/penalty vocabularies are hand-written and were not tuned against labels.
- Gate thresholds were validated by manual audits of the synthetic pool, not against ground truth.

## License
MIT. See [LICENSE](LICENSE).
