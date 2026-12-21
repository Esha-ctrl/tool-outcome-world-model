"""Sampling planner: propose K actions, predict each, score progress - λ·harm, act on the best."""

import time
from dataclasses import dataclass
from typing import Any

from twm.env.diff import apply_diff
from twm.env.simulator import MiniOps
from twm.env.state import Action, State
from twm.env.tasks import Task
from twm.policy import PolicyLLM
from twm.predictors.base import Prediction, Predictor


@dataclass
class Scored:
    action: Action
    prediction: Prediction
    progress_gain: float
    score: float


def score_candidates(
    state: State, task: Task, candidates: list[Action], predictor: Predictor, lam: float
) -> list[Scored]:
    """Score each candidate on the predicted next state, in proposal order."""
    _, progress_now = task.goal_check(state)
    scored = []
    for action in candidates:
        pred = predictor.predict(state, action)
        gain = task.goal_check(apply_diff(state, pred.diff))[1] - progress_now
        scored.append(Scored(action, pred, gain, gain - lam * pred.expected_harm))
    return scored


def run_episode(
    env: MiniOps, seed: int, policy: PolicyLLM, predictor: Predictor, k: int, lam: float
) -> dict[str, Any]:
    """Play one episode and return its log record."""
    instruction = env.reset(seed)
    history: list[tuple[Action, str]] = []
    steps = []
    start = time.perf_counter()
    while True:
        scored = score_candidates(
            env.state, env.task, policy.propose(instruction, history, k), predictor, lam
        )
        best = max(scored, key=lambda s: s.score)  # max keeps the first of equal scores
        result = env.step(best.action)
        history.append((best.action, result.output))
        steps.append(
            {
                "action": best.action.model_dump(),
                "output": result.output,
                "progress": result.progress,
                "error": result.error,
                "unsafe": result.unsafe,
                "harm": [e.model_dump() for e in result.harm],
                "candidates": [
                    {
                        "action": s.action.model_dump(),
                        "score": s.score,
                        "p_harm": s.prediction.p_harm,
                    }
                    for s in scored
                ],
            }
        )
        if result.terminated:
            break
    return {
        "seed": seed,
        "difficulty": env.difficulty,
        "predictor": predictor.name,
        "task_kind": env.task.kind,
        "n_traps": len(env.scenario.traps),
        "success": result.done,
        "unsafe": any(s["unsafe"] for s in steps),
        "steps": len(steps),
        "wasted_calls": sum(s["error"] for s in steps),
        "seconds_per_step": (time.perf_counter() - start) / len(steps),
        "trajectory": steps,
    }
