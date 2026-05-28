"""Visualization helpers for experiment outputs."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.calibration import calibration_curve
from sklearn.metrics import ConfusionMatrixDisplay, PrecisionRecallDisplay, confusion_matrix


def _ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def plot_risk_timeline(test_df: pd.DataFrame, baseline_prob: np.ndarray, model_prob: np.ndarray, output_dir: str | Path) -> None:
    """Plot risk scores against realized next-window SLA violations."""
    output_dir = Path(output_dir)
    _ensure_dir(output_dir)

    sample = test_df.copy().reset_index(drop=True)
    sample["baseline_risk"] = baseline_prob
    sample["model_risk"] = model_prob
    sample = sample.tail(min(350, len(sample)))

    plt.figure(figsize=(12, 5))
    plt.plot(sample["window_id"], sample["baseline_risk"], label="Baseline risk", alpha=0.75)
    plt.plot(sample["window_id"], sample["model_risk"], label="Improved model risk", alpha=0.85)
    violations = sample[sample["sla_violation_next"] == 1]
    plt.scatter(violations["window_id"], np.ones(len(violations)) * 1.04, marker="x", label="Observed next-window violation")
    plt.ylim(-0.03, 1.12)
    plt.xlabel("Window ID")
    plt.ylabel("Risk score")
    plt.title("Short-horizon SLA violation risk timeline")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "risk_timeline.png", dpi=150)
    plt.close()


def plot_precision_recall(y_true: pd.Series, baseline_prob: np.ndarray, model_prob: np.ndarray, output_dir: str | Path) -> None:
    """Save precision-recall curves."""
    output_dir = Path(output_dir)
    _ensure_dir(output_dir)

    plt.figure(figsize=(7, 5))
    PrecisionRecallDisplay.from_predictions(y_true, baseline_prob, name="Baseline")
    PrecisionRecallDisplay.from_predictions(y_true, model_prob, name="Improved model")
    plt.title("Precision-recall comparison")
    plt.tight_layout()
    plt.savefig(output_dir / "precision_recall_curve.png", dpi=150)
    plt.close()


def plot_calibration(y_true: pd.Series, baseline_prob: np.ndarray, model_prob: np.ndarray, output_dir: str | Path) -> None:
    """Save calibration curve."""
    output_dir = Path(output_dir)
    _ensure_dir(output_dir)

    plt.figure(figsize=(7, 5))
    for label, prob in [("Baseline", baseline_prob), ("Improved model", model_prob)]:
        frac_pos, mean_pred = calibration_curve(y_true, prob, n_bins=8, strategy="quantile")
        plt.plot(mean_pred, frac_pos, marker="o", label=label)
    plt.plot([0, 1], [0, 1], linestyle="--", label="Perfect calibration")
    plt.xlabel("Mean predicted risk")
    plt.ylabel("Observed violation rate")
    plt.title("Risk calibration")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "calibration_curve.png", dpi=150)
    plt.close()


def plot_confusion_matrix(y_true: pd.Series, y_prob: np.ndarray, threshold: float, output_dir: str | Path) -> None:
    """Save confusion matrix for the improved model."""
    output_dir = Path(output_dir)
    _ensure_dir(output_dir)

    y_pred = (y_prob >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    display = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["No violation", "Violation"])
    display.plot(values_format="d")
    plt.title("Improved model confusion matrix")
    plt.tight_layout()
    plt.savefig(output_dir / "confusion_matrix.png", dpi=150)
    plt.close()
