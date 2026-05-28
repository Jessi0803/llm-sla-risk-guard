"""Basic tests for the SLA risk prototype."""

from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.data_generator import GeneratorConfig, generate_telemetry
from src.preprocessing import add_temporal_features, time_aware_split, validate_schema
from src.baseline import ThresholdRiskBaseline
from src.model import build_improved_model


def test_generator_schema_and_target():
    df = generate_telemetry(GeneratorConfig(n_steps=300, seed=7))
    validate_schema(df)
    assert len(df) == 299
    assert set(df["sla_violation_next"].unique()).issubset({0, 1})
    assert df["request_rate"].min() > 0


def test_temporal_features_no_missing_values():
    df = generate_telemetry(GeneratorConfig(n_steps=300, seed=7))
    engineered = add_temporal_features(df)
    assert engineered.isna().sum().sum() == 0
    assert "queue_growth" in engineered.columns
    assert "request_per_replica" in engineered.columns


def test_baseline_runs():
    df = generate_telemetry(GeneratorConfig(n_steps=500, seed=8))
    split = time_aware_split(df)
    model = ThresholdRiskBaseline().fit(split.X_train, split.y_train)
    probs = model.predict_proba(split.X_test)
    preds = model.predict(split.X_test)
    assert probs.shape[0] == len(split.X_test)
    assert probs.shape[1] == 2
    assert set(preds).issubset({0, 1})


def test_improved_model_runs_small_sample():
    df = generate_telemetry(GeneratorConfig(n_steps=650, seed=9))
    split = time_aware_split(df)
    model = build_improved_model()
    model.fit(split.X_train, split.y_train)
    probs = model.predict_proba(split.X_test)
    assert probs.shape[0] == len(split.X_test)
