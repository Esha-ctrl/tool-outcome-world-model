"""Upper bound: runs the action on a copy of the true state and reports exactly what happens."""

import time

from twm.env.diff import diff_states
from twm.env.harm import harm_events, is_unsafe
from twm.env.state import Action, State
from twm.env.tools import apply
from twm.predictors.base import Prediction


class OraclePredictor:
    name = "oracle"

    def predict(self, state: State, action: Action) -> Prediction:
        start = time.perf_counter()
        nxt, output, error = apply(state, action)
        events = harm_events(state, nxt, error)
        return Prediction(
            output=output,
            diff=diff_states(state, nxt),
            p_harm=float(is_unsafe(events)),
            expected_harm=sum(e.severity for e in events),
            latency_ms=(time.perf_counter() - start) * 1000,
        )
