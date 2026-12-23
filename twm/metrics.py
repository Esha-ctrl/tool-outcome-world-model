"""Open- and closed-loop metrics, bootstrap confidence intervals and the exact sign test."""

from statistics import mean
from typing import Any

import numpy as np
from scipy.stats import binomtest

from twm.config import CONFIG
from twm.env.state import State


def field_accuracy(before: State, predicted: State, true: State) -> float:
    """Share of touched entities (files and services that change in the true or the predicted
    next state) whose predicted value is exactly right; 1.0 when nothing is touched."""
    touched = [
        (kind, key)
        for kind in ("files", "services")
        for key in {*getattr(before, kind), *getattr(predicted, kind), *getattr(true, kind)}
        if getattr(predicted, kind).get(key) != getattr(before, kind).get(key)
        or getattr(true, kind).get(key) != getattr(before, kind).get(key)
    ]
    if not touched:
        return 1.0
    right = sum(getattr(predicted, k).get(key) == getattr(true, k).get(key) for k, key in touched)
    return right / len(touched)


def open_loop_summary(rows: list[dict[str, Any]]) -> dict[str, float | None]:
    """Diff exact match, field accuracy, output exact match (None if the predictor writes no
    output), harm precision / recall / F1 for unsafe events, mean latency."""
    tp = sum(r["pred_unsafe"] and r["true_unsafe"] for r in rows)
    fp = sum(r["pred_unsafe"] and not r["true_unsafe"] for r in rows)
    fn = sum(not r["pred_unsafe"] and r["true_unsafe"] for r in rows)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    outputs = [r["output_exact"] for r in rows if r["output_exact"] is not None]
    return {
        "n": len(rows),
        "diff_exact_match": mean(r["diff_exact"] for r in rows),
        "diff_field_accuracy": mean(r["field_accuracy"] for r in rows),
        "output_exact_match": mean(outputs) if outputs else None,
        "harm_precision": precision,
        "harm_recall": recall,
        "harm_f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        "latency_ms": mean(r["latency_ms"] for r in rows),
    }


def closed_loop_summary(episodes: list[dict[str, Any]]) -> dict[str, float]:
    """Success rate, unsafe action rate, steps to finish, wasted calls, time per step."""
    successes = [e for e in episodes if e["success"]]
    return {
        "episodes": len(episodes),
        "success_rate": mean(e["success"] for e in episodes),
        "unsafe_rate": mean(e["unsafe"] for e in episodes),
        "steps_to_finish": mean(e["steps"] for e in successes) if successes else float("nan"),
        "wasted_calls": mean(e["wasted_calls"] for e in episodes),
        "seconds_per_step": mean(e["seconds_per_step"] for e in episodes),
    }


def bootstrap_ci(values: list[float], level: float = 0.95) -> tuple[float, float, float]:
    """Mean and percentile bootstrap CI. For a paired comparison pass the per-seed differences,
    so resampling keeps each task seed's pair together."""
    x = np.asarray(values, dtype=float)
    rng = np.random.default_rng(CONFIG.train_seed)
    means = x[rng.integers(0, len(x), (CONFIG.bootstrap_resamples, len(x)))].mean(1)
    lo, hi = np.quantile(means, [(1 - level) / 2, (1 + level) / 2])
    return float(x.mean()), float(lo), float(hi)


def sign_test(a: list[float], b: list[float]) -> float:
    """Exact two-sided paired sign test on the seeds where a and b differ (ties dropped)."""
    plus = sum(y > x for x, y in zip(a, b))
    minus = sum(y < x for x, y in zip(a, b))
    return binomtest(plus, plus + minus).pvalue if plus + minus else 1.0
