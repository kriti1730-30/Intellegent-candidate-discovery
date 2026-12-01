
# ---- bonus_penalty_layer.ipynb cell [0] ----
"""
bonus_penalty_layer.py

BONUS AND PENALTY LAYER, per architecture:

  BONUSES (additive, from descriptions + summary):
    - LLM fine-tuning with real specifics (LoRA, QLoRA, PEFT)
    - Learning-to-rank models owned (XGBoost ranker, LambdaMART, neural LTR)
    - Distributed systems or inference at scale
    - HR-tech or recruiting-tech domain exposure
    - Open source contributions mentioned

  PENALTIES (subtractive, from structure):
    - Title chasing: duration <18mo AND title jumped up
        2+ occurrences -> heavy, 1 occurrence -> mild
    - Consulting-lean career among Gate 2 survivors (consulting > product
      months, but they passed Gate 2 via ML ownership evidence -- Gate 2's
      hard 80%-consulting cutoff already removed the worst cases; this is
      a softer downstream discount for the ones that leaned that way but
      still made it through)
    - CV/speech/robotics with zero NLP/IR/retrieval/ranking signal
        -> heavy penalty (wrong ML sub-domain for this JD)

  Deliberately NOT implemented here, per your explicit correction: notice
  period. You said "dont penalize on notice period, just flag their
  notice period" -- Gate 2 already computes notice_period_flag as
  metadata-only. The original architecture diagram still lists a notice-
  period penalty; this file intentionally omits it per your correction,
  called out here so it's not silently missing.

Bonus/penalty magnitudes are illustrative deltas on the same 0-1 scale as
base_score's components -- tune them if Stage 4 review or your own manual
audits suggest they're miscalibrated. Direction (heavy vs mild) matches
spec; exact numbers are not specified in the architecture, only qualitative
weight.
"""


# ---- bonus_penalty_layer.ipynb cell [1] ----
import re

import pandas as pd

from constants import (
    LORA_QLORA_PEFT_PATTERNS,
    LEARNING_TO_RANK_PATTERNS,
    DISTRIBUTED_SCALE_PATTERNS,
    HR_RECRUITING_TECH_PATTERNS,
    OPEN_SOURCE_PATTERNS,
    CV_SPEECH_ROBOTICS_PATTERNS,
    NLP_IR_PRESENCE_PATTERNS,
    TITLE_SENIORITY_RANK,
    TITLE_CHASING_MAX_DURATION_MONTHS,
)

# ── bonus magnitudes ────────────────────────────────────────────────────
BONUS_LLM_FINETUNE       = 0.05
BONUS_LEARNING_TO_RANK   = 0.05
BONUS_DISTRIBUTED_SCALE  = 0.03
BONUS_HR_RECRUITING_TECH = 0.03
BONUS_OPEN_SOURCE        = 0.02
BONUS_CAP                = 0.15   # total bonus_delta ceiling

# ── penalty magnitudes ──────────────────────────────────────────────────
PENALTY_TITLE_CHASE_HEAVY   = 0.15   # 2+ occurrences
PENALTY_TITLE_CHASE_MILD    = 0.07   # 1 occurrence
PENALTY_CONSULTING_LEAN     = 0.08
PENALTY_CV_SPEECH_ROBOTICS  = 0.20   # heavy -- wrong ML sub-domain entirely
PENALTY_CAP                 = 0.35   # total penalty_delta ceiling
PENALTY_SENIOR_NON_CODER = 0.10   # soft, corroborated version of the retired Gate 2 hard gate

_LORA_RE       = [re.compile(p, re.IGNORECASE) for p in LORA_QLORA_PEFT_PATTERNS]
_LTR_RE        = [re.compile(p, re.IGNORECASE) for p in LEARNING_TO_RANK_PATTERNS]
_DIST_RE       = [re.compile(p, re.IGNORECASE) for p in DISTRIBUTED_SCALE_PATTERNS]
_HRTECH_RE     = [re.compile(p, re.IGNORECASE) for p in HR_RECRUITING_TECH_PATTERNS]
_OSS_RE        = [re.compile(p, re.IGNORECASE) for p in OPEN_SOURCE_PATTERNS]
_CV_RE         = [re.compile(p, re.IGNORECASE) for p in CV_SPEECH_ROBOTICS_PATTERNS]
_NLP_IR_RE     = [re.compile(p, re.IGNORECASE) for p in NLP_IR_PRESENCE_PATTERNS]


# ---- bonus_penalty_layer.ipynb cell [2] ----
def _any_match(text: str, patterns: list) -> bool:
    return bool(text) and any(p.search(text) for p in patterns)


def _dedup_text(career_history: list, dup_pairs: list, summary: str) -> str:
    """Same dedup semantics as Scoring Layer 1 -- drop the second index of
    each duplicate pair, keep everything else, append summary."""
    dup_positions = {b for a, b in (dup_pairs or [])}
    parts = [
        (entry.get("description") or "").strip()
        for i, entry in enumerate(career_history)
        if i not in dup_positions and (entry.get("description") or "").strip()
    ]
    text = " ".join(parts)
    if summary:
        text = f"{text} {summary.strip()}"
    return text


# ---- bonus_penalty_layer.ipynb cell [3] ----
def _compute_bonuses(text: str) -> dict:
    hits = {
        "llm_finetune":       _any_match(text, _LORA_RE),
        "learning_to_rank":   _any_match(text, _LTR_RE),
        "distributed_scale":  _any_match(text, _DIST_RE),
        "hr_recruiting_tech": _any_match(text, _HRTECH_RE),
        "open_source":        _any_match(text, _OSS_RE),
    }
    delta = (
        (BONUS_LLM_FINETUNE if hits["llm_finetune"] else 0)
        + (BONUS_LEARNING_TO_RANK if hits["learning_to_rank"] else 0)
        + (BONUS_DISTRIBUTED_SCALE if hits["distributed_scale"] else 0)
        + (BONUS_HR_RECRUITING_TECH if hits["hr_recruiting_tech"] else 0)
        + (BONUS_OPEN_SOURCE if hits["open_source"] else 0)
    )
    delta = min(delta, BONUS_CAP)
    return {"bonus_delta": round(delta, 4), "bonus_hits": hits}


# ---- bonus_penalty_layer.ipynb cell [4] ----
def _title_seniority_rank(title: str) -> int:
    tokens = (title or "").lower().strip().split()
    for tok in tokens:
        tok_clean = tok.strip(".")
        if tok_clean in TITLE_SENIORITY_RANK:
            return TITLE_SENIORITY_RANK[tok_clean]
    return 2   # no seniority prefix found -- implicit mid-level


# ---- bonus_penalty_layer.ipynb cell [5] ----
def _detect_title_chasing(career_history: list) -> dict:
    """
    Walk career_history in chronological (start_date ascending) order.
    Flag a "jump" whenever a role lasted <18 months AND the NEXT role's
    seniority rank is strictly higher than the current role's.
    """
    ordered = sorted(
        [e for e in career_history if e.get("start_date")],
        key=lambda e: e["start_date"],
    )
    jumps = []
    for i in range(len(ordered) - 1):
        cur, nxt = ordered[i], ordered[i + 1]
        duration = cur.get("duration_months") or 0
        cur_rank = _title_seniority_rank(cur.get("title"))
        nxt_rank = _title_seniority_rank(nxt.get("title"))
        if duration < TITLE_CHASING_MAX_DURATION_MONTHS and nxt_rank > cur_rank:
            jumps.append({
                "from_title": cur.get("title"), "to_title": nxt.get("title"),
                "duration_months": duration,
            })

    n = len(jumps)
    if n >= 2:
        penalty = PENALTY_TITLE_CHASE_HEAVY
    elif n == 1:
        penalty = PENALTY_TITLE_CHASE_MILD
    else:
        penalty = 0.0
    return {"title_chase_penalty": penalty, "title_chase_occurrences": n, "title_chase_jumps": jumps}


# ---- bonus_penalty_layer.ipynb cell [6] ----
def _detect_consulting_lean(consulting_months: int, product_months: int) -> dict:
    """
    Soft downstream discount for Gate-2 survivors who leaned consulting
    over product (Gate 2's own hard 80%-ratio cutoff already removed the
    worst cases -- this only ever fires for candidates who passed Gate 2
    via ML ownership evidence despite a consulting-heavy history).
    """
    is_lean = consulting_months > product_months
    return {
        "consulting_lean_penalty": PENALTY_CONSULTING_LEAN if is_lean else 0.0,
        "consulting_lean": is_lean,
    }


def _detect_cv_speech_robotics_only(text: str) -> dict:
    has_cv = _any_match(text, _CV_RE)
    has_nlp_ir = _any_match(text, _NLP_IR_RE)
    is_wrong_domain = has_cv and not has_nlp_ir
    return {
        "cv_speech_robotics_penalty": PENALTY_CV_SPEECH_ROBOTICS if is_wrong_domain else 0.0,
        "cv_speech_robotics_only": is_wrong_domain,
    }


# ---- bonus_penalty_layer.ipynb cell [7] ----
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


# ---- bonus_penalty_layer.ipynb cell [8] ----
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


# ---- bonus_penalty_layer.ipynb cell [9] ----
def apply_bonus_penalty_layer(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    records = [compute_bonus_penalty(row) for row in df.itertuples()]
    rec_df = pd.DataFrame(records)
    for col in rec_df.columns:
        df[col] = rec_df[col].values
    return df
