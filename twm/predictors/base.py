"""The interface every predictor implements."""

from dataclasses import dataclass
from typing import Protocol

from twm.env.diff import StateDiff
from twm.env.state import Action, State


@dataclass
class Prediction:
    output: str
    diff: StateDiff
    p_harm: float
    expected_harm: float
    latency_ms: float


class Predictor(Protocol):
    name: str

    def predict(self, state: State, action: Action) -> Prediction: ...
