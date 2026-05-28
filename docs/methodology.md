# Methodology

## 1. Study design

This repository studies a short-horizon SLA violation prediction task for an LLM-backed cloud microservice. The unit of analysis is a 5-minute telemetry window. The model observes current and historical service telemetry and estimates whether the next window will exceed the p95 latency SLA.

The task is intentionally narrow. It does not attempt to build a full cloud scheduler. Instead, it focuses on the predictive component that could support proactive resource planning or operational review.

## 2. Synthetic data generation

The synthetic generator creates a time series with the following mechanisms:

- **Daily workload pattern:** request volume follows smooth daily periodicity.
- **Burst process:** short-lived traffic shocks create variable load and queueing.
- **Prompt-token variation:** larger prompts increase compute demand and latency variance.
- **Cache behavior:** cache hit ratio reduces effective latency but can deteriorate during bursts.
- **Replica dynamics:** replica count changes gradually, creating autoscaling lag.
- **Resource pressure:** CPU, memory, and batching pressure respond to request load and prompt-token load.
- **Latency process:** p95 latency combines base latency, queueing delay, token-dependent delay, resource penalties, cache benefit, and tail noise.

The target label is:

```text
sla_violation_next = 1 if next_p95_latency_ms > SLA threshold, else 0
```

This next-window target avoids using future information in the features.

## 3. Preprocessing

The preprocessing module adds time-aware features:

- Lag-1 values for key telemetry signals.
- Rolling means and rolling standard deviations over recent windows.
- Request pressure per replica.
- Token pressure per replica.
- Queue growth.
- Current latency gap to SLA.

Rows are split chronologically into training and testing sets. This is more realistic than random splitting for telemetry data because future windows should not influence past training data.

## 4. Baseline method

The baseline is an interpretable threshold risk score. It combines:

- CPU utilization.
- Queue depth.
- Request rate per replica.
- Current p95 latency pressure.

The training set is used to select a decision threshold that maximizes F1. This baseline represents a simple operational rule that a cloud engineer could inspect and reason about.

## 5. Improved method

The improved method is a calibrated random forest classifier. It uses engineered temporal features and class weighting to address imbalanced risk labels. Calibration converts raw model confidence into more meaningful risk probabilities.

The project uses scikit-learn rather than heavy deep learning frameworks because the goal is a lightweight, reproducible tabular risk model that runs in minutes on a laptop.

## 6. Evaluation

The experiment reports:

- ROC-AUC.
- PR-AUC.
- F1 score.
- Precision.
- Recall.
- Brier score for probability calibration.
- Confusion matrix values.
- A simple cost-sensitive utility score.

False negatives receive a higher penalty than false positives because missed SLA risks can represent avoidable service degradation.

## 7. Reproducibility

The experiment fixes the random seed in the data generator and model configuration. Running:

```bash
python experiments/run_experiment.py
```

recreates the synthetic dataset, model outputs, metrics, feature importance table, and figures.
