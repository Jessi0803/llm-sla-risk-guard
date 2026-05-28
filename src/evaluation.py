"""Evaluation metrics for SLA risk prediction."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def evaluate_predictions(y_true: pd.Series, y_prob: np.ndarray, threshold: float = 0.5) -> Dict[str, Any]:
    """Evaluate binary risk predictions."""
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    # A simple utility: false negatives are more costly than false positives
    # because missed SLA risks may represent preventable service degradation.
    cost = 1.0 * fp + 4.0 * fn
    max_cost = 4.0 * max(int(np.sum(y_true)), 1) + max(int(len(y_true) - np.sum(y_true)), 1)
    utility = 1.0 - cost / max_cost

    return {
        "roc_auc": float(roc_auc_score(y_true, y_prob)) if len(set(y_true)) > 1 else float("nan"),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "brier_score": float(brier_score_loss(y_true, y_prob)),
        "threshold": float(threshold),
        "true_negative": int(tn),
        "false_positive": int(fp),
        "false_negative": int(fn),
        "true_positive": int(tp),
        "cost_sensitive_utility": float(utility),
    }


def compare_models(results: Dict[str, Dict[str, Any]]) -> pd.DataFrame:
    """Convert nested metric dictionaries into a comparison table."""
    rows = []
    for name, metrics in results.items():
        row = {"model": name}
        row.update(metrics)
        rows.append(row)
    return pd.DataFrame(rows)


def save_metrics(results: Dict[str, Dict[str, Any]], path: str | Path) -> None:
    """Save metrics as formatted JSON."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
