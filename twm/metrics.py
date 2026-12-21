"""Closed-loop metrics."""

from statistics import mean
from typing import Any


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
