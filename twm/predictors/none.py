"""Baseline: knows nothing, predicts that nothing changes and nothing is harmful."""

from twm.env.diff import StateDiff
from twm.env.state import Action, State
from twm.predictors.base import Prediction


class NonePredictor:
    name = "none"

    def predict(self, state: State, action: Action) -> Prediction:
        return Prediction(
            output="", diff=StateDiff(), p_harm=0.0, expected_harm=0.0, latency_ms=0.0
        )
