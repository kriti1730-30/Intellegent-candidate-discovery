# Stage 1: download the two models (network allowed here only)
FROM python:3.10-slim AS model-builder
WORKDIR /app
COPY requirements-runtime.txt .
RUN pip install --no-cache-dir -r requirements-runtime.txt
COPY src/pipeline/build_model_cache.py .
ENV MODEL_CACHE_DIR=/app/model_cache
RUN python build_model_cache.py

# Stage 2: offline runtime image
FROM python:3.10-slim
WORKDIR /app
COPY requirements-runtime.txt .
RUN pip install --no-cache-dir -r requirements-runtime.txt
COPY --from=model-builder /app/model_cache /app/model_cache
ENV MODEL_CACHE_DIR=/app/model_cache \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1
COPY src/ ./src/
COPY artifacts/ ./artifacts/
COPY rank.py ./
RUN python -c "from pathlib import Path; assert any(Path('/app/model_cache').iterdir()), 'model cache is empty'"
ENTRYPOINT ["python", "rank.py"]
CMD ["--candidates", "/data/candidates.jsonl", "--out", "/data/submission.csv", "--top-k", "100"]
