"""Transition records for world-model training: (state, action) -> (output, diff, harm)."""

from pathlib import Path
from random import Random
from typing import Any, Literal

from twm.config import CONFIG
from twm.env.diff import diff_states
from twm.env.harm import is_unsafe
from twm.env.simulator import transition
from twm.env.state import Action, State
from twm.logging_utils import read_jsonl

Split = Literal["train", "val", "test"]


def split_of(seed: int) -> Split:
    """Fixed split per task seed, so test scenarios are never seen in training."""
    train, val = CONFIG.split_shares
    r = Random(f"split-{seed}").random()
    return "train" if r < train else "val" if r < train + val else "test"


def load_transitions(data_dir: Path, split: Split) -> list[dict[str, Any]]:
    """All records of one split from every JSONL file in `data_dir`."""
    return [
        r for p in sorted(data_dir.glob("*.jsonl")) for r in read_jsonl(p) if r["split"] == split
    ]


def record(seed: int, difficulty: str, source: str, state: State, action: Action) -> dict[str, Any]:
    t = transition(state, action)
    return {
        "seed": seed,
        "difficulty": difficulty,
        "split": split_of(seed),
        "source": source,
        "state": state.model_dump(),
        "action": action.model_dump(),
        "output": t.output,
        "diff": diff_states(state, t.next_state).model_dump(),
        "harm": [e.model_dump() for e in t.harm],
        "unsafe": is_unsafe(t.harm),
        "error": t.error,
    }
