"""Open-loop evaluation: how well each predictor forecasts held-out transitions.

Runs none, heuristic, oracle and any trained world models given (--tiny, --prompted, --lora,
--full) on one split of a transitions folder, overall and per data source. --sample N scores a fixed
random sample of N transitions instead (for the slow Qwen models on CPU). Writes
results/open_loop/<timestamp>/.
"""

import argparse
import json
from pathlib import Path
from random import Random

from tqdm import tqdm

from twm.config import CONFIG
from twm.env.diff import StateDiff, apply_diff
from twm.env.state import Action, State
from twm.logging_utils import log_mlflow, new_run_dir
from twm.metrics import field_accuracy, open_loop_summary
from twm.predictors.base import Predictor
from twm.predictors.heuristic import HeuristicPredictor
from twm.predictors.learned import LearnedPredictor
from twm.predictors.none import NonePredictor
from twm.predictors.oracle import OraclePredictor
from twm.transitions import load_transitions
from twm.world_models.qwen import QwenWorldModel, pick_shots
from twm.world_models.tiny_transformer import TinyWorldModel


def score(predictor: Predictor, r: dict) -> dict:
    state, action = State(**r["state"]), Action(**r["action"])
    pred = predictor.predict(state, action)
    true_next = apply_diff(state, StateDiff(**r["diff"]))
    pred_next = apply_diff(state, pred.diff)
    return {
        "source": r["source"],
        "diff_exact": pred_next == true_next,
        "field_accuracy": field_accuracy(state, pred_next, true_next),
        "output_exact": pred.output == r["output"] if pred.output else None,
        "pred_unsafe": pred.p_harm >= 0.5,
        "true_unsafe": r["unsafe"],
        "latency_ms": pred.latency_ms,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--split", choices=["val", "test"], default="test")
    p.add_argument("--tiny", type=Path, help="model.pt of a trained tiny world model")
    p.add_argument("--prompted", action="store_true", help="few-shot Qwen2.5-0.5B-Instruct")
    p.add_argument("--lora", type=Path, help="final/ folder of a LoRA run")
    p.add_argument("--full", type=Path, help="final/ folder of a full fine-tune run")
    p.add_argument("--sample", type=int, help="score a fixed random sample of N transitions")
    args = p.parse_args()

    records = load_transitions(args.data, args.split)
    if args.sample:
        records = Random(CONFIG.train_seed).sample(records, args.sample)
    predictors = [NonePredictor(), HeuristicPredictor(), OraclePredictor()]
    if args.tiny:
        predictors.append(LearnedPredictor(TinyWorldModel.load(args.tiny)))
    if args.prompted:
        shots = pick_shots(load_transitions(args.data, "train"))
        predictors.append(LearnedPredictor(QwenWorldModel.load("prompted", shots=shots)))
    for variant in ("lora", "full"):
        if path := getattr(args, variant):
            predictors.append(LearnedPredictor(QwenWorldModel.load(variant, path)))
    print(f"{len(records)} {args.split} transitions, {len(predictors)} predictors")

    results = {}
    for predictor in predictors:
        rows = [score(predictor, r) for r in tqdm(records, predictor.name)]
        results[predictor.name] = {
            "all": open_loop_summary(rows),
            **{
                src: open_loop_summary([r for r in rows if r["source"] == src])
                for src in sorted({r["source"] for r in rows})
            },
        }
        print(predictor.name, json.dumps(results[predictor.name]["all"]))

    run_dir = new_run_dir("open_loop", args.split)
    config = {k: str(v) for k, v in vars(args).items()}
    (run_dir / "metrics.json").write_text(json.dumps({"config": config, **results}, indent=2))
    metrics = {
        f"{name}_{m}": v
        for name, res in results.items()
        for m, v in res["all"].items()
        if v is not None
    }
    log_mlflow("open_loop", {**config, "task_set_version": CONFIG.task_set_version}, metrics)
    print(f"wrote {run_dir / 'metrics.json'}")


if __name__ == "__main__":
    main()
