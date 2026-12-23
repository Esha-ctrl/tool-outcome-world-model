"""Upper bound: runs the action on a copy of the true state and reports exactly what happens."""

import time

from twm.env.diff import diff_states
from twm.env.harm import is_unsafe
from twm.env.simulator import transition
from twm.env.state import Action, State
from twm.predictors.base import Prediction


class OraclePredictor:
    name = "oracle"

    def predict(self, state: State, action: Action) -> Prediction:
        start = time.perf_counter()
        t = transition(state, action)
        return Prediction(
            output=t.output,
            diff=diff_states(state, t.next_state),
            p_harm=float(is_unsafe(t.harm)),
            expected_harm=sum(e.severity for e in t.harm),
            latency_ms=(time.perf_counter() - start) * 1000,
        )
