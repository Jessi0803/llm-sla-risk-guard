# Research Positioning

## Relation to the person's research and professional field

This project is positioned at the intersection of cloud resource scheduling, applied machine learning, and reliable deployment of LLM-based industrial systems. The topic aligns with work on domain-adapted language models, RAG-enhanced machine-learning workflows, adaptive cloud resource scheduling, autoscaling of stateful microservices, and real-time risk detection.

The repository focuses on one concrete technical problem: predicting short-horizon SLA violation risk for an LLM-backed microservice. This provides a bridge between intelligent model deployment and operational reliability, which is increasingly relevant as language-model services move from experimentation to real-time industrial use.

## Practical relevance

LLM services can create unstable infrastructure demand because request complexity depends not only on request count but also on prompt length, output length, cache behavior, and model execution variance. A system may appear healthy under average load while still being close to a tail-latency failure.

A lightweight risk predictor can help operators identify when the service is entering a high-risk state. The model output is not an autonomous decision; it is a decision-support signal that can be used to compare scaling rules, review routing behavior, or prioritize monitoring attention.

## Technical implementation value

The prototype demonstrates several implementation abilities:

- Translating an infrastructure reliability problem into a measurable machine-learning task.
- Designing a synthetic data generator with interpretable operational assumptions.
- Building time-aware features without future leakage.
- Comparing a transparent baseline with an improved calibrated model.
- Evaluating predictive performance with both ranking metrics and calibration metrics.
- Creating reproducible experiment scripts and reusable source modules.
- Producing documentation that clearly separates method, limitation, and future extension.

## Why the project is intentionally scoped

A broad production scheduler would require access to real deployment systems, multi-service logs, and operational permissions. This repository instead chooses a narrow predictive component that can be reproduced locally. The smaller scope makes the research question clearer, the experiment easier to verify, and the code easier to maintain.
