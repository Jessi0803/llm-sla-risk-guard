# llm-sla-risk-guard

A reproducible Python research prototype for predicting short-horizon SLA violation risk in LLM-backed cloud microservices under bursty workload and resource uncertainty.

## Project overview

Modern cloud services increasingly expose LLM-based APIs inside larger microservice workflows. These services face unstable request volume, variable prompt length, model latency variance, queueing effects, and autoscaling delay. This repository studies one narrow problem:

> Can lightweight tabular learning predict whether an LLM-backed service will violate a latency SLA in the next short time window using only recent service telemetry?

The project uses synthetic but realistic telemetry for a single LLM inference microservice. It compares:

1. A transparent baseline threshold policy.
2. An improved machine-learning risk model using engineered temporal features and calibrated probability outputs.

The repository is intentionally small enough to run on a laptop while still reflecting a serious applied research workflow: data generation, preprocessing, baseline modeling, improved modeling, evaluation, visualization, documentation, and tests.

## Research problem

Predict whether an LLM-backed microservice will exceed a p95 latency SLA in the next 5-minute window using recent workload, queue, and resource telemetry.

This is framed as a binary risk-scoring task:

- **Input:** recent telemetry such as request rate, prompt-token load, queue depth, CPU utilization, memory pressure, replica count, cache hit ratio, and autoscaling delay indicators.
- **Output:** probability that the next time window will violate the latency SLA.
- **Decision use:** flag high-risk windows where proactive scaling or routing review may be needed.

## Why the topic matters

LLM services can be expensive and latency-sensitive. Over-provisioning wastes compute, while under-provisioning causes user-facing delays and missed service targets. A lightweight early-warning model can help operators understand when risk is increasing before the SLA violation is fully visible.

This prototype focuses on decision support rather than autonomous production control. It does not claim to replace cloud autoscalers or guarantee real-world reliability.

## Repository structure

```text
llm-sla-risk-guard/
  README.md
  requirements.txt
  LICENSE
  .gitignore
  src/
    data_generator.py
    preprocessing.py
    baseline.py
    model.py
    evaluation.py
    visualization.py
  experiments/
    run_experiment.py
  docs/
    methodology.md
    limitations.md
    research_positioning.md
  tests/
    test_basic.py
```

## Installation

```bash
git clone <your-repo-url>
cd llm-sla-risk-guard
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Quick start

Run the full reproducible experiment:

```bash
python experiments/run_experiment.py
```

The script will:

1. Generate synthetic telemetry.
2. Build time-aware train/test splits.
3. Train a baseline threshold model.
4. Train an improved calibrated random forest model.
5. Evaluate both methods.
6. Save metrics and figures under `outputs/`.

## Methodology summary

The dataset simulates 5-minute telemetry windows for a single LLM inference service. Workload bursts, prompt-token variation, replica adjustment delay, cache behavior, and resource pressure are combined to create a latent latency process. The target label indicates whether the next window's p95 latency crosses the configured SLA threshold.

The baseline uses a manually interpretable risk score based on CPU utilization, queue depth, and request pressure. The improved method uses engineered lag/rolling features and a calibrated machine-learning classifier. Evaluation reports ROC-AUC, PR-AUC, F1, precision, recall, Brier score, confusion matrix values, and a simple cost-sensitive utility score.

## Example output

After running the experiment, you should see output similar to:

```text
Saved synthetic data to outputs/synthetic_telemetry.csv
Saved metrics to outputs/metrics.json

Model comparison
baseline_threshold: roc_auc=0.72, pr_auc=0.55, f1=0.48
calibrated_rf:      roc_auc=0.88, pr_auc=0.74, f1=0.65
```

Exact values may vary slightly by Python and package versions, but the random seed is fixed for reproducibility.

Generated files include:

```text
outputs/
  synthetic_telemetry.csv
  metrics.json
  feature_importance.csv
  risk_timeline.png
  precision_recall_curve.png
  calibration_curve.png
  confusion_matrix.png
```

## Limitations

This is a research prototype using synthetic data. It is not a production autoscaling system. The generator encodes assumptions about latency, queueing, and workload behavior that may differ from a real deployment. See `docs/limitations.md` for details.

## Future work

- Validate the model on real cloud telemetry from Kubernetes, serverless, or inference gateway logs.
- Extend from one service to service dependency graphs.
- Compare with queueing-theory baselines and online learning methods.
- Add counterfactual evaluation of scaling actions.
- Study fairness and robustness across different tenant or request categories.

## Disclaimer

This repository is a research prototype. It is intended for reproducible experimentation and applied analytics demonstration, not for direct production deployment.
