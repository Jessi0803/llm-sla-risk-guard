"""Run the full SLA risk prediction experiment.

Usage:
    python experiments/run_experiment.py
"""

from __future__ import annotations

import sys
from pathlib import Path

# Allow running from repository root without installing as a package.
REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.baseline import ThresholdRiskBaseline
from src.data_generator import GeneratorConfig, generate_telemetry
from src.evaluation import compare_models, evaluate_predictions, save_metrics
from src.model import build_improved_model, extract_feature_importance, fit_model
from src.preprocessing import time_aware_split, validate_schema
from src.visualization import (
    plot_calibration,
    plot_confusion_matrix,
    plot_precision_recall,
    plot_risk_timeline,
)


def main() -> None:
    output_dir = REPO_ROOT / "outputs"
    output_dir.mkdir(exist_ok=True)

    config = GeneratorConfig(n_steps=3500, seed=42, sla_ms=560.0)
    df = generate_telemetry(config)
    validate_schema(df)

    data_path = output_dir / "synthetic_telemetry.csv"
    df.to_csv(data_path, index=False)
    print(f"Saved synthetic data to {data_path}")

    split = time_aware_split(df, test_size=0.25)

    baseline = ThresholdRiskBaseline().fit(split.X_train, split.y_train)
    baseline_prob = baseline.predict_proba(split.X_test)[:, 1]

    improved_model = build_improved_model()
    fit_model(improved_model, split.X_train, split.y_train)
    model_prob = improved_model.predict_proba(split.X_test)[:, 1]

    results = {
        "baseline_threshold": evaluate_predictions(
            split.y_test, baseline_prob, threshold=baseline.threshold_
        ),
        "calibrated_rf": evaluate_predictions(split.y_test, model_prob, threshold=0.5),
    }

    save_metrics(results, output_dir / "metrics.json")
    comparison = compare_models(results)
    comparison.to_csv(output_dir / "model_comparison.csv", index=False)

    feature_importance = extract_feature_importance(improved_model, split.feature_names)
    feature_importance.to_csv(output_dir / "feature_importance.csv", index=False)

    plot_risk_timeline(split.test_df, baseline_prob, model_prob, output_dir)
    plot_precision_recall(split.y_test, baseline_prob, model_prob, output_dir)
    plot_calibration(split.y_test, baseline_prob, model_prob, output_dir)
    plot_confusion_matrix(split.y_test, model_prob, threshold=0.5, output_dir=output_dir)

    print(f"Saved metrics to {output_dir / 'metrics.json'}")
    print("\nModel comparison")
    display_cols = ["model", "roc_auc", "pr_auc", "f1", "precision", "recall", "brier_score", "cost_sensitive_utility"]
    print(comparison[display_cols].round(4).to_string(index=False))
    print("\nTop features")
    print(feature_importance.head(10).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
