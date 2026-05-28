"""Synthetic telemetry generator for LLM-backed microservice SLA risk.

The generator creates a time series of 5-minute service windows. It is designed
for research experimentation rather than production simulation. The variables
are interpretable and intentionally linked to common cloud service operations:
request pressure, prompt-token load, queue depth, resource utilization, replica
count, cache hit ratio, and autoscaling lag.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd


@dataclass
class GeneratorConfig:
    """Configuration for synthetic telemetry generation."""

    n_steps: int = 3000
    seed: int = 42
    sla_ms: float = 560.0
    base_replicas: int = 3
    min_replicas: int = 2
    max_replicas: int = 12
    scale_threshold: float = 0.72
    scale_cooldown_windows: int = 3


def _daily_pattern(t: np.ndarray) -> np.ndarray:
    """Return a smooth daily demand pattern over 5-minute windows."""
    windows_per_day = 288
    phase = 2 * np.pi * (t % windows_per_day) / windows_per_day
    return 1.0 + 0.30 * np.sin(phase - 0.8) + 0.15 * np.sin(2 * phase + 0.3)


def _burst_process(rng: np.random.Generator, n_steps: int) -> np.ndarray:
    """Create short-lived demand bursts using a decaying shock process."""
    bursts = np.zeros(n_steps)
    active = 0.0
    for i in range(n_steps):
        if rng.random() < 0.025:
            active += rng.uniform(0.35, 1.15)
        active *= rng.uniform(0.78, 0.92)
        bursts[i] = active
    return bursts


def generate_telemetry(config: GeneratorConfig | None = None) -> pd.DataFrame:
    """Generate synthetic LLM service telemetry.

    Parameters
    ----------
    config:
        Optional generator configuration.

    Returns
    -------
    pandas.DataFrame
        A time-ordered table with telemetry features and next-window SLA labels.
    """
    config = config or GeneratorConfig()
    rng = np.random.default_rng(config.seed)
    t = np.arange(config.n_steps)

    daily = _daily_pattern(t)
    burst = _burst_process(rng, config.n_steps)
    noise = rng.normal(0, 0.08, config.n_steps)

    request_rate = np.clip(80 * daily * (1 + burst + noise), 15, None)
    avg_prompt_tokens = np.clip(
        rng.lognormal(mean=np.log(850), sigma=0.35, size=config.n_steps),
        200,
        3500,
    )
    prompt_token_rate = request_rate * avg_prompt_tokens / 1000.0

    cache_hit_ratio = np.clip(
        0.48 + 0.12 * np.sin(2 * np.pi * t / 144) - 0.08 * burst + rng.normal(0, 0.05, config.n_steps),
        0.15,
        0.85,
    )

    replicas = np.zeros(config.n_steps, dtype=int)
    replicas[0] = config.base_replicas
    cooldown = 0
    queue_depth = np.zeros(config.n_steps)
    cpu_util = np.zeros(config.n_steps)
    memory_pressure = np.zeros(config.n_steps)
    gpu_batch_pressure = np.zeros(config.n_steps)
    autoscale_pending = np.zeros(config.n_steps, dtype=int)

    for i in range(config.n_steps):
        prev_replicas = replicas[i - 1] if i > 0 else config.base_replicas
        effective_capacity = prev_replicas * 42.0 * (0.85 + 0.15 * cache_hit_ratio[i])
        pressure = request_rate[i] / max(effective_capacity, 1.0)

        prev_queue = queue_depth[i - 1] if i > 0 else 0.0
        queue_depth[i] = max(0.0, 0.70 * prev_queue + 22 * (pressure - 1.0) + rng.normal(0, 2.5))
        cpu_util[i] = np.clip(0.32 + 0.55 * pressure + rng.normal(0, 0.04), 0.05, 1.0)
        memory_pressure[i] = np.clip(
            0.25 + 0.018 * prev_replicas + 0.00012 * avg_prompt_tokens[i] + 0.18 * pressure + rng.normal(0, 0.04),
            0.05,
            1.0,
        )
        gpu_batch_pressure[i] = np.clip(
            0.18 + 0.50 * pressure + 0.18 * (avg_prompt_tokens[i] / 2200) + rng.normal(0, 0.04),
            0.02,
            1.0,
        )

        # Simple autoscaling logic with cooldown and delayed reaction.
        desired = prev_replicas
        if cooldown == 0 and cpu_util[i] > config.scale_threshold:
            desired = min(config.max_replicas, prev_replicas + 1)
            cooldown = config.scale_cooldown_windows
            autoscale_pending[i] = 1
        elif cooldown == 0 and cpu_util[i] < 0.38 and queue_depth[i] < 4:
            desired = max(config.min_replicas, prev_replicas - 1)
            cooldown = config.scale_cooldown_windows
        else:
            cooldown = max(0, cooldown - 1)

        if i + 1 < config.n_steps:
            replicas[i + 1] = desired
        replicas[i] = prev_replicas

    queue_latency = 18 * np.log1p(queue_depth)
    token_latency = 0.08 * avg_prompt_tokens
    resource_penalty = 420 * np.maximum(cpu_util - 0.68, 0) ** 1.6
    memory_penalty = 160 * np.maximum(memory_pressure - 0.78, 0)
    cache_bonus = -90 * cache_hit_ratio
    random_tail = rng.gamma(shape=2.0, scale=22.0, size=config.n_steps)

    p95_latency_ms = (
        250
        + queue_latency
        + token_latency
        + resource_penalty
        + memory_penalty
        + 120 * gpu_batch_pressure
        + cache_bonus
        + random_tail
    )

    # Next-window prediction target. Last row is removed later because target is undefined.
    next_p95_latency_ms = np.roll(p95_latency_ms, -1)
    sla_violation_next = (next_p95_latency_ms > config.sla_ms).astype(int)

    df = pd.DataFrame(
        {
            "window_id": t,
            "request_rate": request_rate,
            "avg_prompt_tokens": avg_prompt_tokens,
            "prompt_token_rate": prompt_token_rate,
            "cache_hit_ratio": cache_hit_ratio,
            "replica_count": replicas,
            "queue_depth": queue_depth,
            "cpu_utilization": cpu_util,
            "memory_pressure": memory_pressure,
            "gpu_batch_pressure": gpu_batch_pressure,
            "autoscale_pending": autoscale_pending,
            "p95_latency_ms": p95_latency_ms,
            "next_p95_latency_ms": next_p95_latency_ms,
            "sla_violation_next": sla_violation_next,
        }
    )

    return df.iloc[:-1].reset_index(drop=True)


if __name__ == "__main__":
    output = generate_telemetry()
    print(output.head())
    print(output["sla_violation_next"].value_counts(normalize=True))
