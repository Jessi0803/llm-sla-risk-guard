"""Preprocessing utilities for SLA risk modeling."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


TARGET = "sla_violation_next"


@dataclass
class SplitData:
    """Container for time-aware train and test splits."""

    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    train_df: pd.DataFrame
    test_df: pd.DataFrame
    feature_names: List[str]


BASE_FEATURES = [
    "request_rate",
    "avg_prompt_tokens",
    "prompt_token_rate",
    "cache_hit_ratio",
    "replica_count",
    "queue_depth",
    "cpu_utilization",
    "memory_pressure",
    "gpu_batch_pressure",
    "autoscale_pending",
    "p95_latency_ms",
]


def add_temporal_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add lag and rolling features that are available at prediction time.

    The target predicts the next window, so all engineered features only use
    current or past telemetry.
    """
    out = df.copy()

    for col in ["request_rate", "queue_depth", "cpu_utilization", "p95_latency_ms", "prompt_token_rate"]:
        out[f"{col}_lag1"] = out[col].shift(1)
        out[f"{col}_roll3_mean"] = out[col].rolling(3, min_periods=1).mean()
        out[f"{col}_roll6_std"] = out[col].rolling(6, min_periods=2).std().fillna(0.0)

    out["request_per_replica"] = out["request_rate"] / out["replica_count"].clip(lower=1)
    out["tokens_per_replica"] = out["prompt_token_rate"] / out["replica_count"].clip(lower=1)
    out["queue_growth"] = out["queue_depth"] - out["queue_depth_lag1"].fillna(out["queue_depth"])
    out["latency_gap_to_sla"] = 560.0 - out["p95_latency_ms"]

    out = out.dropna().reset_index(drop=True)
    return out


def get_feature_names(df: pd.DataFrame) -> List[str]:
    """Return model feature names by excluding labels and bookkeeping columns."""
    excluded = {TARGET, "window_id", "next_p95_latency_ms"}
    return [c for c in df.columns if c not in excluded]


def time_aware_split(df: pd.DataFrame, test_size: float = 0.25) -> SplitData:
    """Create a chronological train/test split."""
    if not 0.1 <= test_size <= 0.5:
        raise ValueError("test_size should be between 0.1 and 0.5 for this prototype.")

    feature_df = add_temporal_features(df)
    feature_names = get_feature_names(feature_df)
    split_idx = int(len(feature_df) * (1 - test_size))

    train_df = feature_df.iloc[:split_idx].reset_index(drop=True)
    test_df = feature_df.iloc[split_idx:].reset_index(drop=True)

    X_train = train_df[feature_names]
    y_train = train_df[TARGET]
    X_test = test_df[feature_names]
    y_test = test_df[TARGET]

    return SplitData(X_train, X_test, y_train, y_test, train_df, test_df, feature_names)


def validate_schema(df: pd.DataFrame) -> None:
    """Check that required columns exist."""
    required = set(BASE_FEATURES + [TARGET])
    missing = sorted(required.difference(df.columns))
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
