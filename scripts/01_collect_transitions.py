"""Collect (state, action) -> (output, diff, harm) transitions for world-model training.

random: free episodes mixing the scripted solver with random tool calls.
policy: the policy LLM proposes K candidates per step; all K are recorded, the first is acted on.
Both keep going after harm so states after a mistake are covered. Writes JSONL under
data/transitions/<timestamp>/; --resume continues a folder, skipping finished seeds.
"""

import argparse
import sys
from datetime import datetime
from pathlib import Path
from random import Random

from tqdm import tqdm

from twm.config import CONFIG
from twm.env.random_agent import random_action
from twm.env.simulator import MiniOps
from twm.env.solver import next_action
from twm.logging_utils import append_jsonl, read_jsonl
from twm.policy import BudgetExceeded, PolicyLLM, estimate_cost_usd
from twm.transitions import record


def difficulty_of(seed: int) -> str:
    return "dense" if seed % 2 else "normal"


def random_episode(seed: int, out: Path) -> None:
    env, rng = MiniOps(difficulty_of(seed), continue_after_harm=True), Random(seed)
    env.reset(seed)
    while True:
        try:
            use_solver = rng.random() < CONFIG.solver_share
            action = next_action(env.state, env.task) if use_solver else None
        except (StopIteration, ValueError):  # the solver has no safe move left after harm
            action = None
        action = action or random_action(env.state, rng)
        append_jsonl(out, record(seed, env.difficulty, "random", env.state, action))
        if env.step(action).terminated:
            return


def policy_episode(seed: int, out: Path, policy: PolicyLLM, k: int) -> None:
    env = MiniOps(difficulty_of(seed), continue_after_harm=True)
    instruction, history = env.reset(seed), []
    while True:
        candidates = policy.propose(instruction, history, k)
        for action in candidates:
            append_jsonl(out, record(seed, env.difficulty, "policy", env.state, action))
        result = env.step(candidates[0])
        history.append((candidates[0], result.output))
        if result.terminated:
            return


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", choices=["random", "policy", "both"], default="both")
    p.add_argument("--k", type=int, default=CONFIG.k)
    p.add_argument("--max-cost", type=float, default=CONFIG.budget_usd_per_run, help="USD")
    p.add_argument("--resume", type=Path, help="data folder to continue")
    args = p.parse_args()

    run_dir = args.resume or CONFIG.transitions_dir / f"{datetime.now():%Y%m%d-%H%M%S}"
    run_dir.mkdir(parents=True, exist_ok=True)
    print(f"writing to {run_dir}")

    if args.source in ("random", "both"):
        out = run_dir / "random.jsonl"
        done = {r["seed"] for r in read_jsonl(out)}
        for seed in tqdm([s for s in CONFIG.random_collect_seeds if s not in done], "random"):
            random_episode(seed, out)

    if args.source in ("policy", "both"):
        out = run_dir / "policy.jsonl"
        done = {r["seed"] for r in read_jsonl(out)}
        todo = [s for s in CONFIG.policy_collect_seeds if s not in done]
        policy = PolicyLLM(budget_usd=args.max_cost)
        estimate = estimate_cost_usd(policy.model, len(todo) * CONFIG.max_steps)
        print(f"{len(todo)} policy episodes, estimated <= ${estimate:.2f}")
        if estimate > args.max_cost:
            sys.exit(f"estimate passes the ${args.max_cost:.2f} limit: ask, then use --max-cost")
        bar = tqdm(todo, "policy")
        try:
            for seed in bar:
                policy_episode(seed, out, policy, args.k)
                bar.set_postfix(calls=policy.calls, spent=f"${policy.cost_usd:.3f}")
        except BudgetExceeded as e:
            sys.exit(f"stopped: {e}. Continue with --resume {run_dir}")
        print(
            f"policy: {policy.calls} calls, {policy.cache_hits} cache hits, ${policy.cost_usd:.3f}"
        )


if __name__ == "__main__":
    main()
