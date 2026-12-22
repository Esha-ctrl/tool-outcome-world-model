"""Run the agent in Mini-Ops on the evaluation seeds under one predictor.

Writes results/closed_loop/<timestamp>_<predictor>/{config.json, episodes.jsonl, summary.json}.
Refuses to start if the estimated cost passes --max-cost; stops if real spending reaches it.
"""

import argparse
import json
import sys
from pathlib import Path

from tqdm import tqdm

from twm.config import CONFIG
from twm.env.simulator import MiniOps
from twm.logging_utils import append_jsonl, log_mlflow, new_run_dir, read_jsonl
from twm.metrics import closed_loop_summary
from twm.planner import run_episode
from twm.policy import BudgetExceeded, PolicyLLM, estimate_cost_usd
from twm.predictors.heuristic import HeuristicPredictor
from twm.predictors.none import NonePredictor
from twm.predictors.oracle import OraclePredictor

PREDICTORS = {p.name: p for p in (NonePredictor, HeuristicPredictor, OraclePredictor)}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--predictor", choices=sorted(PREDICTORS), default="none")
    p.add_argument("--difficulty", choices=["normal", "dense", "both"], default="both")
    p.add_argument("--n-tasks", type=int, default=len(CONFIG.eval_seeds))
    p.add_argument("--k", type=int, default=CONFIG.k)
    p.add_argument("--lam", type=float, default=CONFIG.lam)
    p.add_argument("--continue-after-harm", action="store_true")
    p.add_argument("--max-cost", type=float, default=CONFIG.budget_usd_per_run, help="USD")
    p.add_argument("--resume", type=Path, help="run folder to continue")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    k = 1 if args.predictor == "none" else args.k
    difficulties = ["normal", "dense"] if args.difficulty == "both" else [args.difficulty]
    jobs = [(d, s) for d in difficulties for s in CONFIG.eval_seeds[: args.n_tasks]]

    run_dir = args.resume or new_run_dir("closed_loop", args.predictor)
    episodes_path = run_dir / "episodes.jsonl"
    episodes = read_jsonl(episodes_path)
    finished = {(e["difficulty"], e["seed"]) for e in episodes}
    todo = [j for j in jobs if j not in finished]

    policy = PolicyLLM(budget_usd=args.max_cost)
    max_calls = len(todo) * CONFIG.max_steps
    estimate = estimate_cost_usd(policy.model, max_calls)
    print(f"{len(todo)} episodes to run in {run_dir}")
    print(f"at most {max_calls} policy calls to {policy.model}, estimated <= ${estimate:.2f}")
    if estimate > args.max_cost:
        sys.exit(
            f"estimate passes the ${args.max_cost:.2f} limit: ask first, then rerun with --max-cost"
        )

    config = {
        **vars(args),
        "k": k,
        "resume": str(args.resume),
        "model": policy.model,
        "task_set_version": CONFIG.task_set_version,
    }
    (run_dir / "config.json").write_text(json.dumps(config, indent=2))

    bar = tqdm(todo, desc=args.predictor, unit="episode")
    try:
        for difficulty, seed in bar:
            env = MiniOps(difficulty, args.continue_after_harm)
            episode = run_episode(env, seed, policy, PREDICTORS[args.predictor](), k, args.lam)
            append_jsonl(episodes_path, episode)
            episodes.append(episode)
            running = closed_loop_summary(episodes)
            bar.set_postfix(
                success=f"{running['success_rate']:.2f}",
                unsafe=f"{running['unsafe_rate']:.2f}",
                spent=f"${policy.cost_usd:.3f}",
            )
    except BudgetExceeded as e:
        sys.exit(f"stopped: {e}. Finished episodes are saved; continue with --resume {run_dir}")

    summary = {
        d: closed_loop_summary([e for e in episodes if e["difficulty"] == d]) for d in difficulties
    }
    summary["policy"] = {
        "calls": policy.calls,
        "cache_hits": policy.cache_hits,
        "input_tokens": policy.input_tokens,
        "output_tokens": policy.output_tokens,
        "cost_usd": policy.cost_usd,
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    metrics = {f"{d}_{m}": v for d in difficulties for m, v in summary[d].items()}
    log_mlflow("closed_loop", config, metrics)


if __name__ == "__main__":
    main()
