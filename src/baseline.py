"""Interpretable baseline model for SLA risk scoring."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score


class ThresholdRiskBaseline:
    """Manual threshold model using operational telemetry.

    The model produces a risk score from four intuitive signals:
    CPU pressure, queue pressure, request pressure per replica, and recent
    latency gap. A threshold is selected on the training set to maximize F1.
    """

    def __init__(self) -> None:
        self.threshold_: float = 0.5
        self.score_min_: float = 0.0
        self.score_max_: float = 1.0

    @staticmethod
    def raw_score(X: pd.DataFrame) -> np.ndarray:
        """Compute uncalibrated risk scores."""
        request_per_replica = X["request_rate"] / X["replica_count"].clip(lower=1)
        score = (
            0.38 * X["cpu_utilization"].to_numpy()
            + 0.25 * np.tanh(X["queue_depth"].to_numpy() / 25.0)
            + 0.22 * np.tanh(request_per_replica.to_numpy() / 45.0)
            + 0.15 * np.maximum(0, X["p95_latency_ms"].to_numpy() - 650.0) / 450.0
        )
        return score

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "ThresholdRiskBaseline":
        """Fit score normalization and select a decision threshold."""
        raw = self.raw_score(X)
        self.score_min_ = float(np.min(raw))
        self.score_max_ = float(np.max(raw))

        probs = self.predict_proba(X)[:, 1]
        candidates = np.linspace(0.15, 0.85, 71)
        scores = [f1_score(y, (probs >= th).astype(int), zero_division=0) for th in candidates]
        self.threshold_ = float(candidates[int(np.argmax(scores))])
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Return two-column class probabilities."""
        raw = self.raw_score(X)
        denom = max(self.score_max_ - self.score_min_, 1e-9)
        risk = np.clip((raw - self.score_min_) / denom, 0, 1)
        return np.column_stack([1 - risk, risk])

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Return binary predictions."""
        return (self.predict_proba(X)[:, 1] >= self.threshold_).astype(int)
