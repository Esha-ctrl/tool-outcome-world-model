"""The interface every world model implements."""

from dataclasses import dataclass
from typing import Protocol

from twm.env.diff import StateDiff
from twm.env.state import Action, State


@dataclass
class WorldModelOutput:
    diff: StateDiff
    error: bool
    harm_probs: dict[str, float]  # probability of each harm kind, keyed like CONFIG.severity
    output: str = ""


class WorldModel(Protocol):
    name: str

    def predict(self, state: State, action: Action) -> WorldModelOutput: ...
