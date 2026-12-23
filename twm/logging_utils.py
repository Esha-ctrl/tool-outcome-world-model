"""Run folders, JSONL episode logs and MLflow logging."""

import json
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any

from twm.config import CONFIG


def new_run_dir(kind: str, name: str) -> Path:
    """A fresh, timestamped folder under results/<kind>/; never reuses an old one."""
    path = CONFIG.results_dir / kind / f"{datetime.now():%Y%m%d-%H%M%S}_{name}"
    path.mkdir(parents=True)
    return path


def append_jsonl(path: Path, record: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    lines = path.read_text(encoding="utf-8").splitlines()
    records = [json.loads(line) for line in lines[:-1]]
    try:  # a run killed mid-write leaves a cut-off last line; resuming skips it
        records += [json.loads(line) for line in lines[-1:]]
    except json.JSONDecodeError:
        pass
    return records


def git_commit() -> str:
    return subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()


def log_mlflow(experiment: str, params: dict[str, Any], metrics: dict[str, float]) -> None:
    import mlflow  # here, so Qwen training on Kaggle does not need MLflow installed

    # MLflow 3.x refuses the plain file store; a SQLite file keeps everything in ./mlruns.
    Path("mlruns").mkdir(exist_ok=True)
    mlflow.set_tracking_uri("sqlite:///mlruns/mlflow.db")
    mlflow.set_experiment(experiment)
    with mlflow.start_run():
        mlflow.log_params({**params, "git_commit": git_commit()})
        mlflow.log_metrics(metrics)
