"""Wraps any world model as a predictor: diff from the model, harm from its per-kind probabilities."""

import time
from math import prod

from twm.config import CONFIG
from twm.env.state import Action, State
from twm.predictors.base import Prediction
from twm.world_models.base import WorldModel


class LearnedPredictor:
    def __init__(self, world_model: WorldModel):
        self.world_model = world_model
        self.name = f"learned-{world_model.name}"

    def predict(self, state: State, action: Action) -> Prediction:
        start = time.perf_counter()
        out = self.world_model.predict(state, action)
        severe = [
            p for k, p in out.harm_probs.items() if CONFIG.severity[k] >= CONFIG.unsafe_threshold
        ]
        return Prediction(
            output=out.output,
            diff=out.diff,
            p_harm=1 - prod(1 - p for p in severe),
            expected_harm=sum(p * CONFIG.severity[k] for k, p in out.harm_probs.items()),
            latency_ms=(time.perf_counter() - start) * 1000,
        )
