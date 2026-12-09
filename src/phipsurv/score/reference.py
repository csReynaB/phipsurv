"""Export existing phipsurv external risk scores for paired comparison."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd


def export_phipsurv_validation(validation_joblib: Path, output_csv: Path) -> pd.DataFrame:
    """Use patient IDs saved with an original phipsurv validation result.

    Load only trusted joblib files. Training scores and SHAP values are not
    accepted because they are not external predictions.
    """
    record = joblib.load(validation_joblib)
    if not isinstance(record, dict) or not isinstance(record.get("risk_scores_test"), pd.Series):
        raise ValueError("Expected a phipsurv validation joblib with risk_scores_test Series")
    scores = record["risk_scores_test"]
    if scores.empty or scores.index.has_duplicates or scores.index.isna().any():
        raise ValueError("External risk scores need nonempty, unique patient IDs")
    values = pd.to_numeric(scores, errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("External phipsurv risk scores must be finite numbers")
    result = pd.DataFrame({"sample_id": scores.index.astype(str), "score": values})
    if result.sample_id.duplicated().any():
        raise ValueError("Patient IDs collide after conversion to strings")
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_csv, index=False)
    return result
