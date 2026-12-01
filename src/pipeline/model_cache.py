"""
pipeline/model_cache.py

Single source of truth for loading the two ML models used at RUNTIME
(as opposed to precompute-only time): the Scoring Layer 2 bi-encoder and
the Scoring Layer 3 cross-encoder.

Why this file exists: now that USE_REAL_MODEL=True in Scoring Layer 2,
both models must load with ZERO network access during the ranking step
(submission_spec.md Section 3: "no network during ranking" / "You CANNOT,
during the ranking step: ... Use GPUs. Exceed the runtime/memory limits.").
The only way to get a real HF model with zero network at runtime is to
download it once at BUILD time (`docker build`, which has network) into a
fixed local cache directory, bake that directory into the image, and then
at RUN time force transformers/sentence-transformers to read ONLY from
that local cache (HF_HUB_OFFLINE=1). This module is the one place that
sets those env vars and does the loading, so every caller (Scoring Layer
2's live bi-encoder pass, Scoring Layer 3's live cross-encoder fallback,
and rank.py itself) gets identical offline behavior.

IMPORTANT: import this module BEFORE importing sentence_transformers or
transformers anywhere else in the process. rank.py does this first, on
purpose -- HF's first network probe can happen at import time in some
versions, not just at .from_pretrained() time.
"""
import os
from pathlib import Path
from functools import lru_cache

# Baked into the Docker image by build_model_cache.py at `docker build`
# time (see Dockerfile). Override via env var for local (non-docker) runs
# where you've already run build_model_cache.py yourself.
MODEL_CACHE_DIR = Path(os.environ.get("MODEL_CACHE_DIR", "/app/model_cache"))

BI_ENCODER_NAME = "sentence-transformers/all-MiniLM-L6-v2"
CROSS_ENCODER_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"


def _force_offline() -> None:
    os.environ.setdefault("HF_HOME", str(MODEL_CACHE_DIR))
    os.environ.setdefault("SENTENCE_TRANSFORMERS_HOME", str(MODEL_CACHE_DIR))
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"


_force_offline()


def _require_cache() -> None:
    if not MODEL_CACHE_DIR.exists() or not any(MODEL_CACHE_DIR.iterdir()):
        raise RuntimeError(
            f"MODEL_CACHE_DIR '{MODEL_CACHE_DIR}' is missing or empty. "
            "Run build_model_cache.py (network required, BUILD time only, "
            "e.g. inside the Dockerfile's stage-1 image) before running "
            "rank.py offline. This is expected to fail on a dev machine "
            "that hasn't built the image yet -- it is NOT expected to fail "
            "inside the built Docker image."
        )


@lru_cache(maxsize=1)
def get_bi_encoder():
    """Scoring Layer 2's real bi-encoder, loaded offline from the baked cache."""
    _require_cache()
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(BI_ENCODER_NAME, device="cpu")


@lru_cache(maxsize=1)
def get_cross_encoder():
    """Scoring Layer 3's cross-encoder, loaded offline from the baked cache.
    Only actually invoked for candidate_ids that miss the precomputed
    cache -- see scoring_layer3_runtime.py."""
    _require_cache()
    from sentence_transformers import CrossEncoder
    return CrossEncoder(CROSS_ENCODER_NAME, device="cpu")
