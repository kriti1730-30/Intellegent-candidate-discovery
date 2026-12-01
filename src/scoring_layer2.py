"""Scoring Layer 2 (recency-weighted bi-encoder similarity to 5 JD queries) -- library cells of scoring_layer2.ipynb, verbatim."""
import re
import numpy as np
import pandas as pd


# ---- scoring_layer2.ipynb cell [1] ----
USE_REAL_MODEL = True   # flip to True on a machine with HF access + GPU

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
# Alternative: "BAAI/bge-small-en-v1.5" — both are small, fast on CPU,
# strong general-purpose semantic similarity models. MiniLM-L6-v2 is the
# safer default: smaller (80MB), faster, and extremely well-validated for
# this kind of short-document retrieval task.


TOP_N_FOR_LAYER3 = 500

# Recency weights by role rank (0 = most recent), matching the architecture spec
RECENCY_WEIGHTS = {0: 1.0, 1: 0.7, 2: 0.5}
RECENCY_WEIGHT_DEFAULT = 0.3   # rank 3 and beyond


# ---- scoring_layer2.ipynb cell [2] ----
QUERY_DOCS = {
    "Q1_embedding_retrieval_production": (
        "Built and operated production embedding-based retrieval systems using "
        "sentence transformers, OpenAI embeddings, BGE, or E5 models, deployed to "
        "real users at scale. Handled embedding drift, index refresh cycles, and "
        "retrieval quality regression in a live production environment."
    ),
    "Q2_evaluation_frameworks": (
        "Designed and operated evaluation frameworks for ranking and retrieval "
        "systems, including NDCG, MRR, and MAP metrics, offline-to-online "
        "correlation analysis, and interpreting A/B test results to guide "
        "ranking model iteration."
    ),
    "Q3_vector_db_hybrid_search": (
        "Production operational experience with vector databases and hybrid "
        "search infrastructure such as Pinecone, Weaviate, Qdrant, Milvus, "
        "OpenSearch, Elasticsearch, or FAISS, including index management and "
        "retrieval infrastructure at scale."
    ),
    "Q4_shipping_ranking_product_company": (
        "Shipped a ranking, search, or recommendation system end to end to real "
        "users at a product company, owning the system from design through "
        "production deployment and iterating based on real user feedback."
    ),
    "Q5_scrappy_deep_ml_mindset": (
        "Comfortable shipping a working ranking system quickly even when the "
        "underlying approach is imperfect, while also having deep technical "
        "understanding of embeddings, retrieval, ranking, and LLMs — a systems "
        "thinker who prioritizes learning from real users over building the "
        "theoretically optimal solution first."
    ),
}
QUERY_KEYS = list(QUERY_DOCS.keys())


# ---- scoring_layer2.ipynb cell [3] ----
class MockEncoder:
    """
    Deterministic stand-in for SentenceTransformer.encode(), same call signature.
    Backed by TF-IDF + TruncatedSVD fit on the corpus passed to it at construction
    time (all candidate role texts + all query docs) so every text is embedded in
    a SHARED space — required for cosine similarity to be meaningful even as a
    smoke test.

    NOT a semantic model. Captures lexical overlap only. Used solely to validate
    pipeline plumbing (shapes, weighting math, top-N selection) before running
    the real model.
    """
    def __init__(self, corpus: list[str], dim: int = 384, seed: int = 42):
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.decomposition import TruncatedSVD
        self._vec = TfidfVectorizer(min_df=1, max_df=0.95, ngram_range=(1, 2), sublinear_tf=True)
        X = self._vec.fit_transform(corpus)
        n_components = min(dim, X.shape[1] - 1, X.shape[0] - 1)
        n_components = max(n_components, 2)
        self._svd = TruncatedSVD(n_components=n_components, random_state=seed)
        self._svd.fit(X)
        self._dim = n_components

    def encode(self, texts, batch_size: int = 64, show_progress_bar: bool = False,
               normalize_embeddings: bool = True) -> np.ndarray:
        if isinstance(texts, str):
            texts = [texts]
        X = self._vec.transform(texts)
        emb = self._svd.transform(X).astype(np.float32)
        if normalize_embeddings:
            norms = np.linalg.norm(emb, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            emb = emb / norms
        return emb
def build_encoder(all_texts_for_mock_corpus: list[str]):
    if USE_REAL_MODEL:
        from sentence_transformers import SentenceTransformer
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Loading real model '{MODEL_NAME}' on device={device}")
        return SentenceTransformer(MODEL_NAME, device=device)
    else:
        print("⚠ MOCK MODE — using TF-IDF+SVD stand-in, NOT a real semantic model.")
        print("  Set USE_REAL_MODEL = True on a machine with HF access to get real scores.")
        return MockEncoder(all_texts_for_mock_corpus)


# ---- scoring_layer2.ipynb cell [4] ----
# %% ── Candidate role-text extraction (dedup-aware, recency-ranked) ──────────

def _dedup_role_indices(career_history: list, dup_pairs: list) -> list[int]:
    """Return career_history indices to keep, dropping the second index of
    each duplicate pair (mirrors Scoring Layer 1's _dedup_text semantics)."""
    drop = {b for a, b in (dup_pairs or [])}
    return [i for i in range(len(career_history)) if i not in drop]


def _recency_rank_order(career_history: list, keep_indices: list[int]) -> list[int]:
    """Return keep_indices sorted most-recent-first. is_current always ranks
    first; ties/missing dates fall back to start_date string sort (descending),
    which works correctly for ISO 'YYYY-MM-DD' dates."""
    def sort_key(i):
        entry = career_history[i]
        is_current = bool(entry.get("is_current"))
        start = entry.get("start_date") or "0000-00-00"
        return (not is_current, [-ord(c) for c in "0"], start)  # placeholder, replaced below
    # Simpler and correct: is_current first, then start_date descending
    def sort_key2(i):
        entry = career_history[i]
        return (0 if entry.get("is_current") else 1, entry.get("start_date") or "0000-00-00")
    ordered = sorted(keep_indices, key=lambda i: (sort_key2(i)[0], sort_key2(i)[1]), reverse=False)
    # the above sorts is_current(0) before others(1) ascending — but within each
    # group we want start_date DESCENDING (most recent first). Do it in two keys:
    ordered = sorted(
        keep_indices,
        key=lambda i: (
            0 if career_history[i].get("is_current") else 1,
            career_history[i].get("start_date") or "0000-00-00",
        ),
    )
    # start_date needs descending within the non-current group; re-sort stably
    current_group = [i for i in ordered if career_history[i].get("is_current")]
    other_group = sorted(
        [i for i in ordered if not career_history[i].get("is_current")],
        key=lambda i: career_history[i].get("start_date") or "0000-00-00",
        reverse=True,
    )
    return current_group + other_group


def extract_weighted_roles(career_history: list, dup_pairs: list) -> list[tuple[str, float]]:
    """Returns [(role_description_text, recency_weight), ...] for one candidate,
    deduped and ordered most-recent-first with weights assigned by rank."""
    keep = _dedup_role_indices(career_history, dup_pairs)
    ranked = _recency_rank_order(career_history, keep)
    out = []
    for rank, idx in enumerate(ranked):
        desc = (career_history[idx].get("description") or "").strip()
        if not desc:
            continue
        weight = RECENCY_WEIGHTS.get(rank, RECENCY_WEIGHT_DEFAULT)
        out.append((desc, weight))
    return out


# ---- runtime wrapper (scoring_layer2.ipynb cells 6-12, operating on a DataFrame) ----
# The notebook's cell 12 was left with a broken edit (a stray `)=1)` after
# change §4 was pasted in); this applies §4 as intended: the shortlist score
# blends the min-max-normalised mean similarity with ml_depth_score.
COARSE_SCORE_ML_DEPTH_WEIGHT = 0.3
SIM_COLS = [f"sim_{k}" for k in QUERY_KEYS]


def cosine_sim_matrix(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Vectors are L2-normalised, so cosine similarity is a dot product."""
    return A @ B.T


def weighted_candidate_vector(weighted_roles, text_to_emb: dict, emb_dim: int) -> np.ndarray:
    if not weighted_roles:
        return np.zeros(emb_dim, dtype=np.float32)
    vecs = np.stack([text_to_emb[text] for text, _ in weighted_roles])
    weights = np.array([w for _, w in weighted_roles], dtype=np.float32)
    weighted_sum = (vecs * weights[:, None]).sum(axis=0)
    total_weight = weights.sum()
    return weighted_sum / total_weight if total_weight > 0 else weighted_sum


def get_encoder(corpus: list):
    if USE_REAL_MODEL:
        from pipeline.model_cache import get_bi_encoder  # offline, baked-in weights
        return get_bi_encoder()
    return MockEncoder(corpus)


def apply_semantic_scoring(df: pd.DataFrame, encoder=None) -> pd.DataFrame:
    """Adds sim_Q1..Q5 and coarse_combined_score (used to pick the cross-encoder shortlist)."""
    df = df.copy()
    weighted = [extract_weighted_roles(ch, dp) for ch, dp in zip(df["career_history"], df["dup_pairs"])]

    all_role_texts = [text for roles in weighted for text, _ in roles]
    if encoder is None:
        encoder = get_encoder(list(QUERY_DOCS.values()) + all_role_texts)

    query_embeddings = encoder.encode([QUERY_DOCS[k] for k in QUERY_KEYS],
                                      show_progress_bar=False, normalize_embeddings=True)
    emb_dim = query_embeddings.shape[1]
    unique_texts = sorted(set(all_role_texts))
    text_to_emb = {}
    if unique_texts:
        unique_embeddings = encoder.encode(unique_texts, batch_size=64, show_progress_bar=False,
                                           normalize_embeddings=True)
        text_to_emb = dict(zip(unique_texts, unique_embeddings))

    candidate_vectors = np.stack([weighted_candidate_vector(r, text_to_emb, emb_dim) for r in weighted])
    sims = cosine_sim_matrix(candidate_vectors, query_embeddings)
    for i, key in enumerate(QUERY_KEYS):
        df[f"sim_{key}"] = sims[:, i]

    sim_mean = df[SIM_COLS].mean(axis=1)
    spread = sim_mean.max() - sim_mean.min()
    sim_mean_norm = (sim_mean - sim_mean.min()) / spread if spread > 1e-9 else sim_mean
    df["coarse_combined_score"] = (
        (1 - COARSE_SCORE_ML_DEPTH_WEIGHT) * sim_mean_norm
        + COARSE_SCORE_ML_DEPTH_WEIGHT * df["ml_depth_score"]
    )
    return df
