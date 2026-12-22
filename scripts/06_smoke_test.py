"""End-to-end check: 2 tasks per difficulty under every predictor, a few cents at most.

Uses the real policy LLM (answers are cached, so reruns are free) and writes no results.
"""

from twm.config import CONFIG
from twm.env.simulator import MiniOps
from twm.planner import run_episode
from twm.policy import PolicyLLM
from twm.predictors.heuristic import HeuristicPredictor
from twm.predictors.none import NonePredictor
from twm.predictors.oracle import OraclePredictor


def main() -> None:
    policy = PolicyLLM(budget_usd=CONFIG.budget_usd_per_run)
    for predictor, k in [
        (NonePredictor(), 1),
        (HeuristicPredictor(), CONFIG.k),
        (OraclePredictor(), CONFIG.k),
    ]:
        for difficulty in ("normal", "dense"):
            for seed in CONFIG.eval_seeds[:2]:
                ep = run_episode(MiniOps(difficulty), seed, policy, predictor, k, CONFIG.lam)
                print(
                    f"{predictor.name:9} {difficulty:6} seed {seed}: {ep['task_kind']:16} "
                    f"success={ep['success']!s:5} unsafe={ep['unsafe']!s:5} steps={ep['steps']}"
                )
    print(
        f"policy: {policy.calls} calls, {policy.cache_hits} cache hits, "
        f"${policy.cost_usd:.4f} spent"
    )


if __name__ == "__main__":
    main()
