Optional precomputed cross-encoder cache for the known 100K pool.

`scoring_layer3_cache.pkl` (built offline by `src/scoring_layer3_precompute.ipynb`) maps
candidate_id -> cross-encoder score for the top-500 shortlist. When it is absent, rank.py scores the
shortlist live on CPU with the same model, which is what the published run did.
