"""
pipeline/build_model_cache.py

BUILD-TIME ONLY. Run once, with network, to populate MODEL_CACHE_DIR with
both models' weights so rank.py never needs network at runtime. Invoked
by the Dockerfile's stage-1 RUN step -- never invoked by rank.py itself,
and never runs inside the final runtime image.

Usage (outside Docker, e.g. to refresh a local cache before testing):
    MODEL_CACHE_DIR=./model_cache python pipeline/build_model_cache.py
"""
import os
from pathlib import Path

MODEL_CACHE_DIR = Path(os.environ.get("MODEL_CACHE_DIR", "/app/model_cache"))
MODEL_CACHE_DIR.mkdir(parents=True, exist_ok=True)

# Network IS allowed here -- this is the one place in the whole pipeline
# where that's true. Do NOT set HF_HUB_OFFLINE in this file.
os.environ["HF_HOME"] = str(MODEL_CACHE_DIR)
os.environ["SENTENCE_TRANSFORMERS_HOME"] = str(MODEL_CACHE_DIR)

from sentence_transformers import SentenceTransformer, CrossEncoder

BI_ENCODER_NAME = "sentence-transformers/all-MiniLM-L6-v2"
CROSS_ENCODER_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"

print(f"Downloading bi-encoder '{BI_ENCODER_NAME}' into {MODEL_CACHE_DIR} ...")
SentenceTransformer(BI_ENCODER_NAME)

print(f"Downloading cross-encoder '{CROSS_ENCODER_NAME}' into {MODEL_CACHE_DIR} ...")
CrossEncoder(CROSS_ENCODER_NAME)

print("Model cache ready. The runtime image built from this stage needs "
      "zero network access to load either model.")
