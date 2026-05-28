"""Improved model for SLA violation risk prediction."""

from __future__ import annotations

from dataclasses import dataclass
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


@dataclass
class ModelConfig:
    """Configuration for the improved classifier."""

    n_estimators: int = 220
    max_depth: int = 7
    min_samples_leaf: int = 8
    random_state: int = 42


def build_improved_model(config: ModelConfig | None = None) -> Pipeline:
    """Build a calibrated random forest classifier.

    Tree models do not require scaling, but a scaler is included with
    `with_mean=False` so that the pipeline can be extended to sparse or
    mixed-feature variants later without changing the experiment interface.
    """
    config = config or ModelConfig()
    rf = RandomForestClassifier(
        n_estimators=config.n_estimators,
        max_depth=config.max_depth,
        min_samples_leaf=config.min_samples_leaf,
        class_weight="balanced",
        random_state=config.random_state,
        n_jobs=-1,
    )
    calibrated = CalibratedClassifierCV(rf, method="isotonic", cv=3)
    return Pipeline(
        steps=[
            ("scaler", StandardScaler(with_mean=False)),
            ("classifier", calibrated),
        ]
    )


def fit_model(model: Pipeline, X_train: pd.DataFrame, y_train: pd.Series) -> Pipeline:
    """Fit the model and return it."""
    model.fit(X_train, y_train)
    return model


def extract_feature_importance(model: Pipeline, feature_names: list[str]) -> pd.DataFrame:
    """Estimate feature importance from calibrated random forest folds.

    CalibratedClassifierCV stores one fitted estimator per calibration fold.
    We average the feature importances across these fitted estimators.
    """
    classifier = model.named_steps["classifier"]
    importances = []
    for calibrated_clf in classifier.calibrated_classifiers_:
        estimator = calibrated_clf.estimator
        if hasattr(estimator, "feature_importances_"):
            importances.append(estimator.feature_importances_)

    if not importances:
        return pd.DataFrame({"feature": feature_names, "importance": 0.0})

    avg_importance = sum(importances) / len(importances)
    result = pd.DataFrame({"feature": feature_names, "importance": avg_importance})
    return result.sort_values("importance", ascending=False).reset_index(drop=True)
