"""Source discovery and error, model-name and dimension helpers for both scoring backends."""

from __future__ import annotations

import ast
import re
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "syn_predictions"
PROMPTS_DIR = ROOT / "prompts"
RESULTS_ROOT = ROOT / "results"

# 与原版 VLMEvalKit / MMBench-Video 完全一致的维度映射
MMV_DIMENSIONS: dict[str, list[str]] = {
    "CP": ["Video Topic", "Video Emotion", "Video Scene", "Video Style"],
    "FP-S": [
        "OCR",
        "Object Recognition",
        "Attribute Recognition",
        "Event Recognition",
        "Human Motion",
        "Counting",
    ],
    "FP-C": ["Spatial Relationship", "Human-object Interaction", "Human Interaction"],
    "HL": ["Hallucination"],
    "LR": ["Structuralized Image-Text Understanding", "Mathematical Calculation"],
    "AR": ["Physical Property", "Function Reasoning", "Identity Reasoning"],
    "RR": ["Natural Relation", "Physical Relation", "Social Relation"],
    "CSR": ["Common Sense Reasoning"],
    "TR": ["Counterfactual Reasoning", "Causal Reasoning", "Future Prediction"],
}
L3_DIMS: list[str] = [d for dims in MMV_DIMENSIONS.values() for d in dims]
MMV_DIMENSIONS["Perception"] = [d for k in ("CP", "FP-C", "FP-S", "HL") for d in MMV_DIMENSIONS[k]]
MMV_DIMENSIONS["Reasoning"] = [d for k in ("LR", "AR", "RR", "CSR", "TR") for d in MMV_DIMENSIONS[k]]
MMV_DIMENSIONS["Overall"] = MMV_DIMENSIONS["Perception"] + MMV_DIMENSIONS["Reasoning"]


def is_failed_inference(prediction: str) -> bool:
    return (
        prediction.startswith("Failed to obtain answer via API.")
        or "Video inference failed:" in prediction
    )


def compute_dimension_rating(df: pd.DataFrame) -> dict[str, dict[str, str]]:
    coarse_rating: dict[str, list[float]] = {k: [] for k in MMV_DIMENSIONS}
    fine_rating: dict[str, list[float]] = {k: [] for k in L3_DIMS}

    for _, row in df.iterrows():
        score = row.get("score")
        if score is None or (isinstance(score, float) and np.isnan(score)):
            score_val = -1.0
        else:
            score_val = float(score)

        raw_dim = row.get("dimensions")
        if isinstance(raw_dim, list):
            cates = raw_dim
        else:
            try:
                cates = ast.literal_eval(str(raw_dim))
            except Exception:
                cates = []

        for c in cates:
            if c in fine_rating:
                fine_rating[c].append(score_val)
        for d, members in MMV_DIMENSIONS.items():
            if any(x in members for x in cates):
                coarse_rating[d].append(score_val)

    def fmt_mean(vals: list[float], valid_only: bool) -> str:
        arr = [x for x in vals if x >= 0] if valid_only else [max(x, 0.0) for x in vals]
        if not arr:
            return "NaN"
        return f"{float(np.mean(arr)):.2f}"

    return {
        "coarse_all": {k: fmt_mean(v, False) for k, v in coarse_rating.items()},
        "coarse_valid": {k: fmt_mean(v, True) for k, v in coarse_rating.items()},
        "fine_all": {k: fmt_mean(v, False) for k, v in fine_rating.items()},
        "fine_valid": {k: fmt_mean(v, True) for k, v in fine_rating.items()},
    }


def discover_tasks(models_filter: list[str] | None, run_ratios: str) -> list[Path]:
    if not DATA_DIR.exists():
        raise FileNotFoundError(f"未找到预测数据目录: {DATA_DIR}")
    files = sorted(DATA_DIR.rglob("*.xlsx"))
    selected: list[Path] = []
    for p in files:
        rel = p.relative_to(DATA_DIR)
        if len(rel.parts) != 3:
            continue
        model, cond, fname = rel.parts
        if models_filter and model not in models_filter:
            continue
        if run_ratios != "all":
            # 保留 origin 以及指定 ratio（默认 0.9）
            if cond != "origin" and f"_{run_ratios}.xlsx" not in fname:
                continue
        selected.append(p)
    return selected


def sanitize_model_tag(model_name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", model_name)
