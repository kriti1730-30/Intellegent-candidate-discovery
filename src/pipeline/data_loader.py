"""
pipeline/data_loader.py

Runtime candidate loader for rank.py. Handles the full 100K
candidates.jsonl(.gz) pool, an arbitrary small sandbox sample, and a plain
JSON array (the format of sample_candidates.json), all in the same schema.

Delegates to src/dataLoader.py's load_candidates (flattening + dtypes are
unchanged); a .json array is first rewritten as a temporary .jsonl.
"""
import json
import tempfile
from pathlib import Path

import pandas as pd

from dataLoader import load_candidates as _load_jsonl


def load_candidates(path: str) -> pd.DataFrame:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Candidate file not found: {p}")
    if p.suffix.lower() == ".json":
        records = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(records, dict):
            records = [records]
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp) / "candidates.jsonl"
            tmp_path.write_text("\n".join(json.dumps(r) for r in records), encoding="utf-8")
            return _load_jsonl(tmp_path)
    return _load_jsonl(p)
